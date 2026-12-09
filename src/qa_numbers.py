"""根据问句提供的数值，在本地解读常见指标。"""

import re
import unicodedata
from dataclasses import dataclass


NUMBER = r"[-+]?\d+(?:\.\d+)?"
VALUE_START = r"\s*(?:为|是|约|[:=])?\s*"
VALUE_END = r"(?![\d.a-z]|\s*[-~/–—至到]\s*\d)"
HEART_RATE = r"(?:心率|心跳|脉搏)"
BP_RANGES = {
    "正常血压": (1, "收缩压低于 120 mmHg 且舒张压低于 80 mmHg"),
    "正常高值": (2, "收缩压 120–139 mmHg 或舒张压 80–89 mmHg"),
    "1 级高血压": (3, "收缩压 140–159 mmHg 或舒张压 90–99 mmHg"),
    "2 级高血压": (4, "收缩压 160–179 mmHg 或舒张压 100–109 mmHg"),
    "3 级高血压": (5, "收缩压 ≥180 mmHg 或舒张压 ≥110 mmHg"),
}


@dataclass
class MetricReply:
    text: str
    references: list[int]
    lifestyle_references: list[int]
    urgent_symptoms: bool


def interpret(question: str, *, youth_mode: bool = False) -> MetricReply | None:
    """解读本地指标，并为混合提问选取相关的通用科普资料。"""
    query = unicodedata.normalize("NFKC", question).lower()
    age = re.search(r"(?<![\d.-])(\d{1,3})\s*(?:周岁|岁)", query)
    is_youth = int(age[1]) < 18 if age else youth_mode
    height = re.search(rf"身高{VALUE_START}({NUMBER})\s*(厘米|cm|米|m)?(?![厘公米]){VALUE_END}", query)
    weight = re.search(rf"体重{VALUE_START}({NUMBER})\s*(公斤|千克|kg|斤)?(?![磅两克千公斤]){VALUE_END}", query)
    bmi_input = re.search(rf"(?:\bbmi|体质指数){VALUE_START}({NUMBER})(?![\d.]|\s*[-~/–—至到]\s*\d)", query)
    pulse = re.search(rf"{HEART_RATE}{VALUE_START}({NUMBER})\s*(?:次(?:\s*/\s*(?:分钟|分))?|bpm)?{VALUE_END}", query)
    bp_pair = re.search(rf"血压{VALUE_START}({NUMBER})\s*/\s*({NUMBER})(?![\d.])", query)
    systolic = re.search(rf"(?:收缩压|高压){VALUE_START}({NUMBER})(?![\d.])", query)
    diastolic = re.search(rf"(?:舒张压|低压){VALUE_START}({NUMBER})(?![\d.])", query)
    has_pulse = pulse or re.search(rf"{HEART_RATE}\s*(?:偏|过|太|很|得|有点)?\s*(?:快|慢|高|低|不齐)", query)
    has_body_values = height or weight or bmi_input or re.search(r"(?:身高|体重)\s*(?:为|是|:|=)?\s*[-+]?\d", query)
    parts, refs = [], []
    underweight = False

    if has_body_values:
        bmi, calculation = None, ""
        if height and weight:
            meters = float(height[1])
            if height[2] in ("cm", "厘米") or (not height[2] and meters >= 3):
                meters /= 100
            kg = float(weight[1]) / (2 if weight[2] == "斤" else 1)
            if 0.5 <= meters <= 2.8 and 0 < kg <= 700:
                bmi = kg / meters**2
                conversion = f"{float(weight[1]):g} 斤 = " if weight[2] == "斤" else ""
                calculation = (f"身高 {meters * 100:g} 厘米（{meters:g} 米），体重 {conversion}{kg:g} 公斤。"
                               f"BMI = {kg:g} ÷ {meters:g}² ≈ **{bmi:.1f}**。 [12] ")
                refs.append(12)
        elif bmi_input and float(bmi_input[1]) > 0:
            bmi = float(bmi_input[1])
            calculation = f"你提供的 BMI 是 **{bmi:g}**。 "

        if bmi is None:
            parts.append("**BMI**　请提供明确的身高和体重，例如「身高 162 厘米，体重 45 公斤」。")
        elif is_youth:
            parts.append(f"**BMI**　{calculation}青少年的 BMI 需要结合年龄和性别对应的标准解读。 [39]")
            refs.append(39)
        elif age and int(age[1]) >= 80:
            parts.append(f"**BMI**　{calculation}高龄老人的 BMI 适宜范围需结合高龄人群参考标准。 [39]")
            refs.append(39)
        else:
            if bmi < 18.5:
                underweight = True
                category, interval = "偏瘦", "BMI 低于 18.5"
            elif bmi < 24:
                category, interval = "正常", "18.5 ≤ BMI < 24.0"
            elif bmi < 28:
                category, interval = "超重", "24.0 ≤ BMI < 28.0"
            else:
                category, interval = "肥胖", "BMI ≥ 28.0"
            age_context = f"按你提供的 {int(age[1])} 岁" if age else "以成年人为例"
            parts.append(f"**BMI**　{calculation}{age_context}，参照中国成人标准属于 **{category}** 范围（{interval}）。 [11]")
            refs.append(11)

    if bp_pair or (systolic and diastolic):
        high, low = (map(float, bp_pair.groups()) if bp_pair else (float(systolic[1]), float(diastolic[1])))
        if "kpa" in query:
            parts.append("**血压**　请提供以 mmHg 为单位的收缩压和舒张压，以便和指南的范围比较。")
        elif not 0 < low < high:
            parts.append("**血压**　请确认数值顺序为收缩压 / 舒张压，并核对两个读数。")
        elif is_youth:
            parts.append(f"**血压**　你提供的是 **{high:g}/{low:g} mmHg**。儿童和青少年的血压应使用相应年龄的标准评估。")
        elif high < 120 and low < 80 and (high < 90 or low < 60):
            parts.append(f"**血压**　**{high:g}/{low:g} mmHg** 有读数低于成人参考下限（收缩压 90 或舒张压 60 mmHg）。"
                         "如果反复测到类似读数或有不适，请就医评估。 [40]")
            refs.append(40)
        else:
            from src.data_prep import classify_bp

            category = classify_bp(high, low)
            ref, interval = BP_RANGES[category]
            parts.append(f"**血压**　按成人诊室血压标准，**{high:g}/{low:g} mmHg** 属于 **{category}** 范围。"
                         f"该档标准为{interval}。 [{ref}] 两项读数按较高一档分级，单次读数仅反映当次血压水平。 [6]")
            refs.extend((ref, 6))
    elif systolic or diastolic:
        parts.append("**血压**　请补充收缩压和舒张压两个读数，例如「血压 150/95 mmHg」。")

    if has_pulse:
        reference = ("儿童和青少年的静息心率参考范围与年龄有关。" if is_youth
                     else "多数成年人的静息心率参考范围为 60–100 次/分。")
        context = "请补充安静休息时的每分钟心率，以及心率偏快是在什么情况下出现、持续多久。"
        if pulse and float(pulse[1]) > 0:
            rate = float(pulse[1])
            context = f"你提供的心率是 **{rate:g} 次/分**。"
            if re.search(r"运动后|跑步后|锻炼后|爬楼后", query):
                context += "请补充安静休息后的心率。"
            elif not is_youth:
                relation = "高于" if rate > 100 else "低于" if rate < 60 else "在"
                context += f"如果是在安静休息时测得，这个读数{relation}成人静息参考范围。"
        parts.append(f"**心率**　{context}{reference} [37] "
                     "如果突然心跳很快并伴有胸痛、呼吸困难或晕厥，请立即拨打 120。 [38]")
        refs.extend((37, 38))

    if not parts:
        return None

    lifestyle_refs = []
    urgent_symptoms = bool(re.search(r"胸痛|呼吸困难|晕厥|喘不过气", query))
    if not urgent_symptoms:
        diet = re.search(r"饮食|膳食|营养|三餐|怎么吃|吃什么|喝什么|吃些什么|食物", query)
        routine = re.search(r"生活|作息|睡眠|运动建议|怎么运动|能运动吗|日常", query)
        if diet:
            lifestyle_refs.append(41 if underweight else 15)
        if routine:
            lifestyle_refs.append(16)
        if (diet or routine) and has_pulse:
            lifestyle_refs.append(42)
    return MetricReply("\n\n".join(parts), refs, lifestyle_refs, urgent_symptoms)
