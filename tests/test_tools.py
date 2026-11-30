"""Offline tests for the data-analyst tools. No API key or network needed."""

import asyncio
import sys

import pandas as pd

sys.path.insert(0, ".")

from main import (  # noqa: E402
    _SESSION_DATA,
    describe_columns,
    filter_rows,
    group_by_aggregate,
    load_file,
)

CSV = "region,product,revenue,units\nEMEA,widget,1200,10\nEMEA,gadget,800,4\nAPAC,widget,950,7\nAMER,widget,1500,12\nAPAC,gadget,,2\n"
TSV = "name\tage\tcity\nAda\t36\tLondon\nGrace\t45\tNYC\nAda\t36\tLondon\n"
HTML = "<html><body><table><tr><th>city</th><th>pop</th></tr><tr><td>Paris</td><td>2100000</td></tr><tr><td>Lyon</td><td>520000</td></tr></table></body></html>"
TXT_TABLE = "a;b\n1;2\n3;4\n"
TXT_PLAIN = "first line\nsecond line\nthird line"


def ctx(session: str):
    from mistralai import agents as a

    return a.ToolCallbackContext(a.CallbackSession(id=session, turn_id="t-1"), tool_call_id="c-1")


def check(name, condition):
    status = "ok" if condition else "FAIL"
    print(f"{status}: {name}")
    if not condition:
        raise AssertionError(name)


async def main():
    c = ctx("s1")
    out = load_file(c, CSV, "sales.csv")
    check("csv rows", out["rows"] == 5)
    check("csv columns", [c2["name"] for c2 in out["columns"]] == ["region", "product", "revenue", "units"])
    check("csv missing detected", out["columns"][2]["missing"] == 1)

    out = load_file(ctx("s2"), TSV, "people.tsv")
    check("tsv parsed", out["rows"] == 3 and out["columns"][0]["name"] == "name")

    out = load_file(ctx("s3"), HTML, "page.html")
    check("html table", out["rows"] == 2 and out["columns"][0]["name"] == "city")

    out = load_file(ctx("s4"), TXT_TABLE, "notes.txt")
    check("txt delimiter sniffed", out["rows"] == 2 and out["columns"][-1]["name"] == "b")

    out = load_file(ctx("s5"), TXT_PLAIN, "log.txt")
    check("txt fallback to lines", out["rows"] == 3 and out["columns"][0]["name"] == "line")

    d = describe_columns(ctx("s1"))
    rev = next(c2 for c2 in d["columns"] if c2["name"] == "revenue")
    check("describe numeric stats", rev["min"] == 800 and rev["max"] == 1500 and rev["mean"] == 1112.5)
    reg = next(c2 for c2 in d["columns"] if c2["name"] == "region")
    check("describe categorical sample", reg["unique"] == 3 and len(reg["sample_values"]) == 3)

    f = filter_rows(ctx("s1"), "region", "equals", value="EMEA")
    check("filter equals", f["matching_rows"] == 2)
    f = filter_rows(ctx("s1"), "revenue", "greater_than", value=900)
    check("filter greater_than", f["matching_rows"] == 3)
    f = filter_rows(ctx("s1"), "region", "in", value=["EMEA", "APAC"])
    check("filter in", f["matching_rows"] == 4)
    f = filter_rows(ctx("s1"), "revenue", "between", value=800, value_end=1200)
    check("filter between", f["matching_rows"] == 3)
    f = filter_rows(ctx("s1"), "product", "contains", value="adge")
    check("filter contains", f["matching_rows"] == 2)
    f = filter_rows(ctx("s1"), "revenue", "is_null")
    check("filter is_null", f["matching_rows"] == 1)

    g = group_by_aggregate(ctx("s1"), ["region"], {"revenue": ["sum", "mean"], "units": ["sum"]})
    rows = {r["region"]: r for r in g["rows"]}
    check("group sum", rows["EMEA"]["revenue_sum"] == 2000)
    check("group mean", rows["APAC"]["revenue_mean"] == 950.0)
    check("group count of groups", g["group_count"] == 3)

    g = group_by_aggregate(ctx("s1"), ["region", "product"], {"revenue": ["count"]})
    check("group by two columns", g["group_count"] == 5)

    from mistralai import agents as a

    try:
        describe_columns(ctx("s-unknown"))
        check("missing session raises ToolError", False)
    except a.ToolError:
        check("missing session raises ToolError", True)

    try:
        filter_rows(ctx("s1"), "nope", "equals", value=1)
        check("unknown column raises", False)
    except Exception as e:
        check("unknown column raises ToolError", "No column" in str(e))

    try:
        group_by_aggregate(ctx("s1"), ["region"], {"revenue": ["explode"]})
        check("unknown agg raises", False)
    except Exception as e:
        check("unknown agg raises ToolError", "Unknown aggregation" in str(e))

    print("all tool tests passed")


if __name__ == "__main__":
    asyncio.run(main())
    _SESSION_DATA.clear()
