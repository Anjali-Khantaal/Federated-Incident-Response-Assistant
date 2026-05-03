from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets"
ASSETS.mkdir(exist_ok=True)

W, H = 1400, 840
BG = "white"
TEXT = "#1f2937"
MUTED = "#6b7280"
ACCENT = "#2563eb"
ACCENT2 = "#16a34a"
ACCENT3 = "#d97706"
CARD = "#f8fafc"
BORDER = "#d1d5db"


def font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",
    ]
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def rounded(draw: ImageDraw.ImageDraw, xy, fill=CARD, outline=BORDER, width=2, radius=24):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, start, end, color=TEXT, width=5):
    draw.line([start, end], fill=color, width=width)
    ex, ey = end
    sx, sy = start
    dx = ex - sx
    signx = 1 if dx >= 0 else -1
    draw.polygon(
        [
            (ex, ey),
            (ex - 18 * signx, ey - 10),
            (ex - 18 * signx, ey + 10),
        ],
        fill=color,
    )


def wrap_text(text: str, text_font: ImageFont.ImageFont, max_width: int) -> str:
    lines: list[str] = []
    for raw_line in text.splitlines():
        words = raw_line.split()
        if not words:
            lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            if text_font.getlength(candidate) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return "\n".join(lines)


def draw_wrapped(
    draw: ImageDraw.ImageDraw,
    xy,
    text: str,
    text_font: ImageFont.ImageFont,
    fill: str,
    max_width: int,
    spacing: int = 8,
) -> None:
    draw.multiline_text(
        xy,
        wrap_text(text, text_font, max_width),
        font=text_font,
        fill=fill,
        spacing=spacing,
    )


def card_text(
    draw: ImageDraw.ImageDraw,
    box,
    title: str,
    body: str,
    title_fill: str = TEXT,
    title_size: int = 27,
    body_size: int = 20,
) -> None:
    x1, y1, x2, _ = box
    padding = 28
    max_width = x2 - x1 - padding * 2
    draw_wrapped(draw, (x1 + padding, y1 + 26), title, font(title_size, True), title_fill, max_width, spacing=6)
    draw_wrapped(draw, (x1 + padding, y1 + 82), body, font(body_size), MUTED, max_width, spacing=7)


def architecture():
    img = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(img)

    draw.text((56, 40), "Federated Incident Response Assistant", font=font(38, True), fill=TEXT)
    draw.text((56, 92), "Flower trains the classifier. Retrieval stays local. DSPy / NeMo power the answer layer.", font=font(20), fill=MUTED)

    boxes = {
        "user": (60, 210, 320, 380),
        "frontend": (420, 180, 730, 410),
        "server": (830, 180, 1320, 410),
        "c1": (60, 545, 410, 785),
        "c2": (525, 545, 875, 785),
        "c3": (990, 545, 1340, 785),
    }
    rounded(draw, boxes["user"], fill="#eff6ff")
    rounded(draw, boxes["frontend"], fill="#eef2ff")
    rounded(draw, boxes["server"], fill="#ecfeff")
    rounded(draw, boxes["c1"], fill="#f0fdf4")
    rounded(draw, boxes["c2"], fill="#fff7ed")
    rounded(draw, boxes["c3"], fill="#faf5ff")

    card_text(draw, boxes["user"], "User", "Asks questions\nViews charts\nReads retrieved docs")
    card_text(draw, boxes["frontend"], "Streamlit Frontend", "• dashboard\n• client explorer\n• chat demo\n• README assets")
    card_text(draw, boxes["server"], "Flower Server + Global Model", "• FedAvg aggregation\n• global checkpoints\n• metrics.json\n• shared classifier", title_size=25)

    for label, key in [("Detector Ops", "c1"), ("Accelerator Ops", "c2"), ("Grid Platform", "c3")]:
        card_text(
            draw,
            boxes[key],
            label,
            "Local only:\n• tickets\n• runbooks\n• TF-IDF retrieval\n• DSPy/NeMo answer layer",
            title_size=25,
            body_size=19,
        )

    arrow(draw, (320, 295), (420, 295), color=ACCENT)
    arrow(draw, (730, 295), (830, 295), color=ACCENT)
    arrow(draw, (980, 410), (235, 545), color=ACCENT2)
    arrow(draw, (1075, 410), (700, 545), color=ACCENT3)
    arrow(draw, (1170, 410), (1165, 545), color="#7c3aed")
    label_box = (555, 452, 845, 500)
    rounded(draw, label_box, fill="white", outline="#e5e7eb", width=1, radius=16)
    draw.text((584, 463), "model weights + metrics", font=font(19, True), fill=TEXT)

    img.save(ASSETS / "architecture.png")


def privacy():
    img = Image.new("RGB", (W, 560), BG)
    draw = ImageDraw.Draw(img)
    draw.text((60, 38), "Privacy flow", font=font(36, True), fill=TEXT)
    draw.text((60, 86), "Raw data stays put. Parameters and aggregate metrics move.", font=font(20), fill=MUTED)

    left = (70, 180, 455, 470)
    center = (505, 180, 895, 470)
    right = (945, 180, 1330, 470)
    rounded(draw, left, fill="#f0fdf4")
    rounded(draw, center, fill="#eef2ff")
    rounded(draw, right, fill="#fee2e2")

    draw.text((130, 220), "Stays local", font=font(30, True), fill=ACCENT2)
    draw.text((125, 282), "• tickets\n• runbooks\n• user questions\n• retrieval context", font=font(22), fill=TEXT)

    draw.text((590, 220), "Moves in FL", font=font(30, True), fill=ACCENT)
    draw.text((565, 282), "• model weights\n• aggregate metrics\n• round config", font=font(22), fill=TEXT)

    draw.text((1020, 220), "Never upload", font=font(30, True), fill="#b91c1c")
    draw.text((1000, 282), "• raw documents\n• user identities\n• private ticket history", font=font(22), fill=TEXT)

    arrow(draw, (455, 325), (505, 325), color=ACCENT)
    arrow(draw, (895, 325), (945, 325), color="#b91c1c")
    img.save(ASSETS / "privacy_flow.png")


def ui_mock():
    img = Image.new("RGB", (W, 900), BG)
    draw = ImageDraw.Draw(img)
    draw.text((42, 32), "UI preview", font=font(34, True), fill=TEXT)
    draw.text((42, 74), "A schematic mock-up for the GitHub README.", font=font(18), fill=MUTED)

    rounded(draw, (40, 120, 1360, 860), fill="#f8fafc")
    rounded(draw, (70, 160, 420, 820), fill="white")
    rounded(draw, (450, 160, 1340, 500), fill="white")
    rounded(draw, (450, 530, 1340, 820), fill="white")

    draw.text((95, 185), "Controls", font=font(28, True), fill=TEXT)
    draw_wrapped(
        draw,
        (95, 240),
        "Client: Detector Ops\nBackend: DSPy + Ollama\nQuestion: restart unhealthy service\n[ Generate answer ]",
        font(21),
        MUTED,
        285,
        spacing=8,
    )

    draw.text((480, 185), "Training dashboard", font=font(28, True), fill=TEXT)
    draw.line([(500, 420), (620, 350), (760, 320), (920, 250), (1100, 220), (1290, 200)], fill=ACCENT, width=6)
    draw.line([(500, 455), (620, 430), (760, 370), (920, 340), (1100, 300), (1290, 270)], fill=ACCENT2, width=6)
    draw.text((500, 230), "global accuracy", font=font(18), fill=ACCENT)
    draw.text((500, 260), "client eval accuracy", font=font(18), fill=ACCENT2)

    draw.text((480, 560), "Chat answer + sources", font=font(28, True), fill=TEXT)
    sample = (
        "Detected intent: Service restart\n\n"
        "1. Drain new traffic from the gateway.\n"
        "2. Restart the service.\n"
        "3. Watch worker heartbeats for 2 minutes.\n\n"
        "Escalate to Platform Ops if restart fails twice."
    )
    draw_wrapped(draw, (500, 620), sample, font(20), TEXT, 420, spacing=8)
    draw.text((990, 620), "Retrieved docs", font=font(22, True), fill=TEXT)
    rounded(draw, (965, 660, 1310, 785), fill="#eef2ff")
    draw_wrapped(
        draw,
        (990, 690),
        "• Event Builder Restart\n• Prompt Queue Triage\n• VPN Recovery",
        font(19),
        TEXT,
        285,
        spacing=8,
    )
    img.save(ASSETS / "ui_mock.png")


def gif_frames():
    frames = []
    labels = [
        "1. local training",
        "2. send weights",
        "3. aggregate on server",
        "4. broadcast global model",
    ]
    for step in range(4):
        img = Image.new("RGB", (1100, 520), "white")
        draw = ImageDraw.Draw(img)
        draw.text((35, 24), "Federated round", font=font(34, True), fill=TEXT)
        draw.text((35, 72), labels[step], font=font(22), fill=MUTED)

        boxes = [
            (80, 180, 280, 390),
            (450, 110, 650, 320),
            (820, 180, 1020, 390),
        ]
        colors = ["#dcfce7", "#dbeafe", "#ffedd5"]
        names = ["Client A", "Server", "Client B"]
        for box, color, name in zip(boxes, colors, names):
            rounded(draw, box, fill=color)
            draw.text((box[0] + 40, box[1] + 55), name, font=font(28, True), fill=TEXT)

        if step == 0:
            draw.text((110, 285), "train", font=font(34, True), fill=ACCENT2)
            draw.text((850, 285), "train", font=font(34, True), fill=ACCENT3)
        elif step == 1:
            arrow(draw, (280, 285), (450, 215), color=ACCENT)
            arrow(draw, (820, 285), (650, 215), color=ACCENT)
            draw.text((455, 350), "weight updates", font=font(22, True), fill=TEXT)
        elif step == 2:
            draw.text((490, 220), "FedAvg", font=font(34, True), fill=ACCENT)
        else:
            arrow(draw, (650, 215), (820, 285), color=ACCENT)
            arrow(draw, (450, 215), (280, 285), color=ACCENT)
            draw.text((420, 350), "new global checkpoint", font=font(22, True), fill=TEXT)

        frames.append(img)

    frames[0].save(
        ASSETS / "federated_rounds.gif",
        save_all=True,
        append_images=frames[1:],
        duration=900,
        loop=0,
    )


if __name__ == "__main__":
    architecture()
    privacy()
    ui_mock()
    gif_frames()
