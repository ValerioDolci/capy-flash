"""Grafana's built-in panels. Keep display settings separate from capy-flash queries."""

from string import ascii_uppercase

SOURCE = {"type": "prometheus", "uid": "${source}"}
LATEST = {"calcs": ["last"], "fields": "", "values": False}
CYAN, AMBER, LIME = "#1BA9CF", "#D1A12D", "#98CC62"


def text(html):
    return dict(type="text", title="", transparent=True, options=dict(mode="html", content=html))


def target(expr, name="", ref="A", *, instant=False):
    return dict(refId=ref, expr=expr, legendFormat=name, instant=instant, range=not instant, editorMode="code")


def fixed(color):
    return dict(mode="fixed", fixedColor=color)


def override(name, color, *, dashed=False):
    properties = [dict(id="color", value=fixed(color))]
    if dashed:
        properties.append(dict(id="custom.lineStyle", value=dict(fill="dash", dash=[7, 3])))
    return dict(matcher=dict(id="byName", options=name), properties=properties)


def stat(title, expr, *, unit="none", color="green", alert=None, states=None, description=None):
    fields = dict(color=fixed(color), unit=unit, decimals=0, noValue="—")
    if states:
        fields["mappings"] = [dict(type="value", options=states)]
    if alert:
        fields["color"] = dict(mode="thresholds")
        fields["thresholds"] = dict(mode="absolute", steps=[dict(value=None, color="text"), dict(value=1, color=alert)])
    panel = dict(
        type="stat",
        title=title,
        datasource=SOURCE,
        targets=[target(expr, instant=True)],
        fieldConfig=dict(defaults=fields, overrides=[]),
        options=dict(
            reduceOptions=LATEST,
            colorMode="value" if alert or states else "none",
            graphMode="none",
            textMode="value",
            justifyMode="start",
            text=dict(valueSize=24),
        ),
    )
    if description:
        panel["description"] = description
    return panel


def chart(title, unit, series, *, decimals=0, description=None, fill=12, steps=False, minimum=0):
    """Each series supplies a legend, a PromQL expression and its trace color."""
    custom = dict(
        lineWidth=2,
        fillOpacity=fill,
        gradientMode="opacity",
        showPoints="never",
        spanNulls=False,
        axisBorderShow=False,
        scaleDistribution=dict(type="linear"),
    )
    if steps:
        custom["lineInterpolation"] = "stepAfter"
    fields = dict(unit=unit, decimals=decimals, color=fixed(series[0][2]), custom=custom)
    if minimum is not None:
        fields["min"] = minimum
    panel = dict(
        type="timeseries",
        title=title,
        datasource=SOURCE,
        transparent=True,
        targets=[target(expr, name, ascii_uppercase[i]) for i, (name, expr, _) in enumerate(series)],
        fieldConfig=dict(defaults=fields, overrides=[override(name, color) for name, _, color in series[1:]]),
        options=dict(
            legend=dict(showLegend=True, displayMode="table", placement="bottom", calcs=["last", "max"]),
            tooltip=dict(mode="multi", sort="desc"),
        ),
    )
    if description:
        panel["description"] = description
    return panel


def gpu_chart(title, expr, unit, *, decimals=0, minimum=0):
    panel = chart(
        title,
        unit,
        [("GPU {{device}}", expr, CYAN)],
        decimals=decimals,
        minimum=minimum,
        description="Device-wide NVML readings. Missing fields are omitted.",
    )
    fields = panel["fieldConfig"]["defaults"]
    if unit == "percentunit":
        fields["max"] = 1
    # Assign colors by CUDA ID, even if a reading is missing on one board.
    fields["color"] = dict(mode="palette-classic")
    panel["fieldConfig"]["overrides"] = [override("GPU 0", CYAN), override("GPU 1", AMBER, dashed=True)]
    return panel


def gpu_load(expr):
    return dict(
        type="bargauge",
        title="Load",
        datasource=SOURCE,
        transparent=True,
        targets=[target(expr, "GPU {{device}}", instant=True)],
        fieldConfig=dict(
            defaults=dict(unit="percentunit", min=0, max=1, decimals=1, color=dict(mode="palette-classic")),
            overrides=[override("GPU 0", "#38B8D7"), override("GPU 1", "#F4BC43")],
        ),
        options=dict(
            orientation="horizontal",
            displayMode="basic",
            showUnfilled=True,
            reduceOptions=LATEST,
            minVizHeight=8,
            sizing="manual",
            maxVizHeight=38,
            minVizWidth=0,
            namePlacement="top",
            text=dict(titleSize=12, valueSize=18),
        ),
    )


def layout(rows):
    """Stack rows on Grafana's 24-column grid. Panel IDs stay stable when a row moves."""
    panels = {}
    y = 0
    for height, columns in rows:
        x = 0
        for panel_id, width, panel in columns:
            if panel_id in panels:
                raise ValueError(f"Duplicate panel ID {panel_id}")
            panels[panel_id] = dict(id=panel_id, gridPos=dict(x=x, y=y, w=width, h=height), **panel)
            x += width
        if x != 24:
            raise ValueError(f"Row at y={y} spans {x} columns, expected 24")
        y += height
    return [panels[key] for key in sorted(panels)]
