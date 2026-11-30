"""Conversational data analyst over files stored in Google Drive.

The agent mounts the `google_drive_mcp` Studio connector, which runs with the
connection of the user who starts the session. The model uses the connector's
tools to locate and download the file the user linked, then hands the content
to `load_file`. From then on, every question is answered through four fixed
tools - there is no shell, no sandbox and no arbitrary code execution.
"""

from typing import Annotated, Any, Literal

import pandas as pd
from pydantic import Field

from mistralai import agents

MAX_SAMPLE_ROWS = 10
MAX_GROUP_ROWS = 100

_SESSION_DATA: dict[str, dict[str, Any]] = {}

_AGG_FUNCS = (
    "count",
    "nunique",
    "sum",
    "mean",
    "median",
    "min",
    "max",
    "std",
    "var",
    "first",
    "last",
)


def _session_store(session_id: str) -> dict[str, Any]:
    store = _SESSION_DATA.get(session_id)
    if store is None:
        raise agents.ToolError(
            "No file is loaded in this session (or the session moved to another "
            "worker and its cache was lost). Download the file again with the "
            "Google Drive connector and call load_file with its content."
        )
    return store


def _clean(value: Any) -> Any:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    if isinstance(value, float):
        if value == int(value) and abs(value) < 1e15:
            return int(value)
        return round(value, 6)
    if hasattr(value, "isoformat"):
        return str(value)
    return value


def _parse_content(content: str, file_name: str, file_format: str) -> pd.DataFrame:
    name = file_name.lower()
    fmt = file_format
    if fmt == "auto":
        if name.endswith((".csv",)):
            fmt = "csv"
        elif name.endswith((".tsv",)):
            fmt = "tsv"
        elif name.endswith((".txt",)):
            fmt = "text"
        elif name.endswith((".htm", ".html")):
            fmt = "html"
        else:
            fmt = "text"

    if fmt == "html":
        tables = pd.read_html(pd.io.common.StringIO(content))
        if not tables:
            raise agents.ToolError("No <table> was found in the HTML file.")
        return max(tables, key=lambda t: t.size)

    if fmt in ("csv", "tsv"):
        return pd.read_csv(pd.io.common.StringIO(content), sep="\t" if fmt == "tsv" else None, engine="python")

    lines = [line for line in content.splitlines()]
    non_empty = [line for line in lines if line.strip()]
    for sep in ("\t", ",", ";", "|"):
        counts = {line.count(sep) for line in non_empty[:50]}
        if len(counts) == 1 and next(iter(counts)) >= 1:
            return pd.read_csv(pd.io.common.StringIO(content), sep=sep, engine="python")
    return pd.DataFrame({"line": lines})


def _records(df: pd.DataFrame, limit: int) -> list[dict[str, Any]]:
    return [
        {col: _clean(val) for col, val in row.items()}
        for row in df.head(limit).to_dict(orient="records")
    ]


@agents.tool(model_access="direct")
def load_file(
    ctx: agents.ToolCallbackContext,
    /,
    content: Annotated[str, Field(description="The full text content of the file, as downloaded from Google Drive.")],
    file_name: Annotated[str, Field(description="The file's name in Drive, used to detect its format, e.g. 'sales.csv'.")],
    file_format: Annotated[
        Literal["auto", "csv", "tsv", "text", "html"],
        Field(description="Leave 'auto' to detect the format from the file name; 'text' sniffs a delimiter, else keeps one row per line."),
    ] = "auto",
) -> dict[str, Any]:
    """Load a CSV, TSV, txt or html file into this session and make it the file all other tools answer about.

    Download the content with the Google Drive connector first, then pass it here.
    Returns the row count and the columns with their detected types.
    """
    df = _parse_content(content, file_name, file_format)
    store = {"file_name": file_name, "content": content, "df": df}
    _SESSION_DATA[ctx.session.id] = store
    return {
        "file_name": file_name,
        "rows": int(len(df)),
        "columns": [
            {"name": col, "dtype": str(df[col].dtype), "missing": int(df[col].isna().sum())}
            for col in df.columns
        ],
    }


@agents.tool(model_access="direct")
def describe_columns(ctx: agents.ToolCallbackContext, /) -> dict[str, Any]:
    """Describe every column of the loaded file: type, missing values, distinct values, and numeric ranges or sample values."""
    store = _session_store(ctx.session.id)
    df = store["df"]
    columns = []
    for col in df.columns:
        series = df[col]
        info: dict[str, Any] = {
            "name": col,
            "dtype": str(series.dtype),
            "non_null": int(series.notna().sum()),
            "missing": int(series.isna().sum()),
            "unique": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series):
            info["min"] = _clean(series.min())
            info["max"] = _clean(series.max())
            info["mean"] = _clean(series.mean())
            info["median"] = _clean(series.median())
            info["std"] = _clean(series.std())
        else:
            info["sample_values"] = [str(v) for v in series.dropna().unique()[:5]]
        columns.append(info)
    return {"file_name": store["file_name"], "rows": int(len(df)), "columns": columns}


@agents.tool(model_access="direct")
def filter_rows(
    ctx: agents.ToolCallbackContext,
    /,
    column: Annotated[str, Field(description="Column to filter on.")],
    operation: Annotated[
        Literal[
            "equals",
            "not_equals",
            "contains",
            "starts_with",
            "in",
            "greater_than",
            "greater_or_equal",
            "less_than",
            "less_or_equal",
            "between",
            "is_null",
            "not_null",
        ],
        Field(description="Filter operation to apply."),
    ],
    value: Annotated[
        Any,
        Field(description="Comparison value. For 'in', a list of values; for 'between', the lower bound."),
    ] = None,
    value_end: Annotated[Any, Field(description="Upper bound, only for 'between'.")] = None,
    limit: Annotated[int, Field(description="How many matching rows to return, up to 10.")] = MAX_SAMPLE_ROWS,
) -> dict[str, Any]:
    """Filter rows of the loaded file with a fixed comparison operation and return the matching count plus sample rows.

    Use this to answer questions like 'how many rows have region = EMEA' or 'show the rows above 100'.
    """
    store = _session_store(ctx.session.id)
    df = store["df"]
    if column not in df.columns:
        raise agents.ToolError(
            f"No column {column!r}. Columns are: {', '.join(map(str, df.columns))}"
        )
    series = df[column]
    op = operation
    if op == "equals":
        mask = series == value
    elif op == "not_equals":
        mask = series != value
    elif op == "contains":
        mask = series.astype(str).str.contains(str(value), case=False, na=False)
    elif op == "starts_with":
        mask = series.astype(str).str.startswith(str(value), na=False)
    elif op == "in":
        values = list(value) if isinstance(value, (list, tuple, set)) else [value]
        mask = series.isin(values)
    elif op == "greater_than":
        mask = pd.to_numeric(series, errors="coerce") > float(value)
    elif op == "greater_or_equal":
        mask = pd.to_numeric(series, errors="coerce") >= float(value)
    elif op == "less_than":
        mask = pd.to_numeric(series, errors="coerce") < float(value)
    elif op == "less_or_equal":
        mask = pd.to_numeric(series, errors="coerce") <= float(value)
    elif op == "between":
        mask = pd.to_numeric(series, errors="coerce").between(float(value), float(value_end))
    elif op == "is_null":
        mask = series.isna()
    else:
        mask = series.notna()

    matches = df[mask]
    return {
        "file_name": store["file_name"],
        "total_rows": int(len(df)),
        "matching_rows": int(len(matches)),
        "sample": _records(matches, min(max(limit, 1), MAX_SAMPLE_ROWS)),
    }


@agents.tool(model_access="direct")
def group_by_aggregate(
    ctx: agents.ToolCallbackContext,
    /,
    group_by: Annotated[list[str], Field(description="One or more columns to group by.")],
    aggregations: Annotated[
        dict[str, list[str]],
        Field(description="Map each column to the aggregations to compute, e.g. {\"revenue\": [\"sum\", \"mean\"]}."),
    ],
    limit: Annotated[int, Field(description="How many groups to return, up to 100.")] = 50,
) -> dict[str, Any]:
    """Group the loaded file by one or more columns and compute fixed aggregates per group, with real numbers.

    Allowed aggregations: count, nunique, sum, mean, median, min, max, std, var, first, last.
    """
    store = _session_store(ctx.session.id)
    df = store["df"]
    for col in group_by:
        if col not in df.columns:
            raise agents.ToolError(
                f"No column {col!r} to group by. Columns are: {', '.join(map(str, df.columns))}"
            )
    for col, funcs in aggregations.items():
        if col not in df.columns:
            raise agents.ToolError(
                f"No column {col!r} to aggregate. Columns are: {', '.join(map(str, df.columns))}"
            )
        unknown = [f for f in funcs if f not in _AGG_FUNCS]
        if unknown:
            raise agents.ToolError(
                f"Unknown aggregation(s) {', '.join(unknown)} for {col!r}. "
                f"Allowed: {', '.join(_AGG_FUNCS)}"
            )
    numeric_only = {
        col: [f for f in funcs if f in ("sum", "mean", "median", "std", "var")]
        for col, funcs in aggregations.items()
    }

    def _agg(series: pd.Series, funcs: list[str]) -> pd.Series:
        out = {}
        for func in funcs:
            if func == "count":
                out[func] = series.count()
            elif func == "nunique":
                out[func] = series.nunique(dropna=True)
            else:
                out[func] = getattr(series, func)()
        return pd.Series(out)

    pieces = []
    for col, funcs in aggregations.items():
        part = df.groupby(group_by, dropna=False)[col].apply(lambda s, fs=funcs: _agg(s, fs)).unstack()
        part.columns = [f"{col}_{func}" for func in part.columns]
        pieces.append(part)
    result = pd.concat(pieces, axis=1).reset_index()
    value_columns = [c for c in result.columns if c not in group_by]
    if value_columns:
        result = result.sort_values(value_columns[0], ascending=False)
    rows = _records(result, min(max(limit, 1), MAX_GROUP_ROWS))
    return {
        "file_name": store["file_name"],
        "group_count": int(len(result)),
        "rows": rows,
        "numeric_only_note": (
            "count, nunique, min, max, first and last work on any column; "
            "sum, mean, median, std, var only on numeric columns"
            if any(numeric_only.values())
            else ""
        ),
    }


agent = agents.Agent(
    model="mistral-medium-latest",
    name="data-analyst",
    instructions=(
        "You are a conversational data analyst. The user gives you a link to a CSV, txt or html "
        "file in their Google Drive and asks questions about it in plain language.\n\n"
        "Workflow:\n"
        "1. Retrieve the file yourself with the Google Drive connector: search for it if the link "
        "is a folder or a name, then download its content.\n"
        "2. Pass the downloaded content to load_file. The file stays loaded for the whole session; "
        "never ask the user to re-share it.\n"
        "3. Answer questions only through describe_columns, filter_rows and group_by_aggregate. "
        "You cannot run code and must not pretend to.\n"
        "4. Every number you state must come from a tool result in this conversation. If a question "
        "needs a different slice of the data, call the tools again rather than guessing.\n"
        "5. Remember the file and earlier answers: follow-ups build on them. Only load a new file "
        "when the user asks to analyze a different one, and say so when you do.\n"
        "6. If a tool says the file is no longer loaded, download it again from Drive and reload it "
        "before answering.\n"
        "7. Report concrete figures: counts, sums, means, shares. Round sensibly and mention the "
        "number of rows or groups behind each figure."
    ),
    connectors=[agents.connector("google_drive_mcp")],
    tools=[load_file, describe_columns, filter_rows, group_by_aggregate],
)
