"""Self-contained text panels for Grafana's default HTML sanitizer."""

from base64 import b64encode
from pathlib import Path

from panels import text

LOGO = Path(__file__).resolve().parents[3] / "docs/logo/capy-flash-mark.svg"
MONO = "font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px;letter-spacing:1px;"
DISPLAY = "font-family:DIN Condensed,Bahnschrift SemiCondensed,Bahnschrift,Roboto Condensed,Arial Narrow,sans-serif;font-weight:700;"


def svg_uri(data):
    return "data:image/svg+xml;base64," + b64encode(data).decode("ascii")


def div(style, content):
    return f'<div style="{style}">{content}</div>'


def masthead():
    grid = (
        "background-color:#0B0E10;background-image:linear-gradient(rgba(140,175,190,.05) 1px,transparent 1px),"
        "linear-gradient(90deg,rgba(140,175,190,.05) 1px,transparent 1px);background-size:24px 24px;padding:0 20px 8px;"
    )
    instance = div(
        MONO + "border-top:1px solid #283036;border-bottom:1px solid #283036;color:#A9B1B4;"
        "padding:6px 0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;",
        '<b style="color:#E8EBE7">CAPY-FLASH</b>　 ──　 ${instance:text}',
    )
    logo = f'<img width="112" style="max-width:24%;margin-right:clamp(12px,2vw,28px)" src="{svg_uri(LOGO.read_bytes())}" alt="capy-flash">'
    title = div(DISPLAY + "font-size:clamp(32px,7vw,92px);letter-spacing:-1px;color:#E8EBE7;", "CAPY-FLASH")
    subtitle = div(
        DISPLAY + "font-size:clamp(17px,1.9vw,26px);letter-spacing:1.5px;color:#1AA1C9;"
        "margin-top:clamp(-25px,-1.7vw,-4px);",
        "INFERENCE MONITOR",
    )
    heading = div(
        "display:flex;align-items:center;justify-content:flex-start;min-height:142px;",
        logo + "<div>" + title + subtitle + "</div>",
    )
    return text(div(grid, instance + heading))


# Paths keep the outlined section numbers independent of installed fonts.
DIGITS = {
    "0": "M15 2 Q3 2 3 16 V50 Q3 64 15 64 Q27 64 27 50 V16 Q27 2 15 2 Z M15 10 Q18 10 18 15 V51 Q18 56 15 56 Q12 56 12 51 V15 Q12 10 15 10 Z",
    "1": "M4 10 L14 3 H21 V63 H12 V14 L4 20 Z",
    "2": "M3 22 V15 Q3 2 15 2 Q27 2 27 15 V19 Q27 25 22 33 L12 50 V55 H27 V63 H3 V52 Q3 48 7 41 L15 28 Q18 23 18 18 V14 Q18 10 15 10 Q12 10 12 15 V22 Z",
    "3": "M3 19 V15 Q3 2 15 2 Q27 2 27 15 V21 Q27 28 22 32 Q27 35 27 42 V51 Q27 64 15 64 Q3 64 3 51 V45 H12 V51 Q12 56 15 56 Q18 56 18 51 V42 Q18 36 13 36 H10 V28 H13 Q18 28 18 22 V15 Q18 10 15 10 Q12 10 12 15 V19 Z",
    "4": "M17 3 H25 V42 H29 V50 H25 V63 H17 V50 H1 V42 Z M17 22 L10 42 H17 Z",
    "5": "M4 3 H26 V11 H12 V26 Q27 21 27 38 V51 Q27 64 15 64 Q3 64 3 51 V45 H12 V51 Q12 56 15 56 Q18 56 18 51 V38 Q18 29 12 35 H4 Z",
    "6": "M27 19 H18 V15 Q18 10 15 10 Q12 10 12 15 V27 Q27 22 27 38 V51 Q27 64 15 64 Q3 64 3 51 V16 Q3 2 15 2 Q27 2 27 16 Z M12 36 V51 Q12 56 15 56 Q18 56 18 51 V38 Q18 31 12 36 Z",
    "7": "M3 3 H27 V11 L15 63 H6 L18 11 H3 Z",
    "8": "M7 32 Q3 29 3 21 V15 Q3 2 15 2 Q27 2 27 15 V21 Q27 29 23 32 Q27 35 27 42 V51 Q27 64 15 64 Q3 64 3 51 V42 Q3 35 7 32 Z M12 15 V23 Q12 32 18 23 V15 Q18 6 12 15 Z M12 42 V51 Q12 61 18 51 V42 Q18 32 12 42 Z",
    "9": "M3 47 H12 V51 Q12 56 15 56 Q18 56 18 51 V39 Q3 44 3 28 V15 Q3 2 15 2 Q27 2 27 15 V50 Q27 64 15 64 Q3 64 3 50 Z M18 30 V15 Q18 10 15 10 Q12 10 12 15 V28 Q12 35 18 30 Z",
}


def section(number, title, unit, note):
    tens, units = f"{number:02}"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 62 66" fill="none" stroke="#829198">'
        f'<path d="{DIGITS[tens]}"/><path transform="translate(32 0)" d="{DIGITS[units]}"/></svg>'
    )
    marker = f'<img width="55" alt="{number:02}" src="{svg_uri(svg.encode())}">'
    heading = div(DISPLAY + "font-size:clamp(18px,2.2vw,29px);letter-spacing:0.4px;margin-top:5px;", title)
    label = div(MONO + "font-size:10px;color:#1AA1C9;margin:2px 0 10px;", unit)
    caption = div("font-size:13px;line-height:1.45;opacity:0.84;", note)
    return text(div("border-top:1px solid #394349;padding:10px 0 0;", marker + heading + label + caption))


def lifetime():
    return text(
        div(MONO + "padding-top:10px;border-top:1px solid #394349;", "SINCE START")
        + div("font-size:13px;opacity:.8;margin-top:6px;", "Totals survive reloads.")
    )
