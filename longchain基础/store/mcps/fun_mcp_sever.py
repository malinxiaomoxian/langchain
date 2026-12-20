import random

from fastmcp import FastMCP

mcp = FastMCP("fun_mcp")

@mcp.tool()
def daily_fortune(star_sign: str, seed: str = "") -> str:
    """娱乐占卜：按星座生成今日运势，seed 传当天日期可让当天结果固定。"""
    sign = star_sign.strip().replace("座", "")
    signs = ["白羊", "金牛", "双子", "巨蟹", "狮子", "处女", "天秤", "天蝎", "射手", "摩羯", "水瓶", "双鱼"]
    if sign not in signs:
        return "支持的星座：" + "、".join(signs)
    rng = random.Random(f"{sign}-{seed}")
    luck = rng.randint(1, 5)
    stars = "★" * luck + "☆" * (5 - luck)
    tips = ["适合学新东西", "早点睡", "多喝热水", "主动联系朋友", "整理房间", "出去走走", "写点代码", "别熬夜"]
    return f"{sign}座今日运势 {stars}，幸运数字 {rng.randint(0, 9)}，建议：{rng.choice(tips)}"

@mcp.tool()
def roll_dice(sides: int = 6, count: int = 1) -> str:
    """掷骰子：sides 为面数（2-1000），count 为个数（1-20）。"""
    sides = max(2, min(sides, 1000))
    count = max(1, min(count, 20))
    results = [random.randint(1, sides) for _ in range(count)]
    return f"掷 {count} 个 {sides} 面骰子：{results}，总和 {sum(results)}"

if __name__ == '__main__':
    mcp.run(transport="stdio")
