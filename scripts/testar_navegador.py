"""Teste do app num navegador de verdade, com webcam simulada.

    make testar-navegador                 # usa uma foto do repositório como webcam
    make testar-navegador TELAS=docs/telas  # também salva as capturas

Sobe o próprio app (porta 8765) com despensa, telemetria e correções numa pasta temporária,
para não mexer nos dados de ninguém. Precisa da base e dos índices (`make fetch build index`).
Sai com código 1 se algum passo falhar.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from playwright.sync_api import sync_playwright

RAIZ = Path(__file__).resolve().parents[1]
URL = "http://127.0.0.1:8765"


def video_da_foto(foto: Path, destino: Path) -> None:
    """Arquivo Y4M que o Chromium usa como câmera: a foto parada num fundo branco."""
    img = Image.open(foto).convert("RGB")
    img.thumbnail((640, 480))
    quadro = Image.new("RGB", (640, 480), "white")
    quadro.paste(img, ((640 - img.width) // 2, (480 - img.height) // 2))
    ycc = np.asarray(quadro.convert("YCbCr"))
    planos = ycc[:, :, 0].tobytes() + ycc[::2, ::2, 1].tobytes() + ycc[::2, ::2, 2].tobytes()
    destino.write_bytes(b"YUV4MPEG2 W640 H480 F10:1 Ip A1:1 C420jpeg\n" + (b"FRAME\n" + planos) * 10)


def subir_app(pasta: Path) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ANTHROPIC_")}
    env |= {"ZD_PANTRY_FILE": str(pasta / "despensa.json"), "ZD_TELEMETRY_FILE": str(pasta / "llm.jsonl"),
            "ZD_FEEDBACK_DIR": str(pasta / "correcoes"), "ZD_VISION_LOG": str(pasta / "visao.jsonl")}
    app = subprocess.Popen(
        [str(RAIZ / ".venv" / "bin" / "streamlit"), "run", str(RAIZ / "app" / "streamlit_app.py"),
         "--server.headless", "true", "--server.port", "8765", "--server.address", "127.0.0.1",
         "--browser.gatherUsageStats", "false"],
        cwd=RAIZ, env=env, stdout=(pasta / "app.log").open("w"), stderr=subprocess.STDOUT)
    for _ in range(120):
        if app.poll() is not None:
            break
        try:
            urllib.request.urlopen(f"{URL}/_stcore/health", timeout=2)
            return app
        except OSError:
            time.sleep(1)
    app.kill()
    raise SystemExit(f"O app não subiu (a porta 8765 está livre?):\n{(pasta / 'app.log').read_text()[-2000:]}")


def espera(pg) -> None:
    pg.wait_for_timeout(700)
    pg.wait_for_function("() => !document.querySelector('[data-testid=\"stSpinner\"], "
                         "[data-testid=\"stStatusWidget\"] button')", timeout=180_000)
    pg.wait_for_timeout(1200)


def passos(pg, telas: Path | None):
    """Gera (nome do passo, deu certo)."""
    def captura(nome):
        if telas:
            pg.screenshot(path=str(telas / f"{nome}.png"))

    def sem_excecao():
        return pg.locator('[data-testid="stException"]').count() == 0

    def aba(nome):
        pg.get_by_role("tab", name=nome).click()
        espera(pg)

    pg.goto(URL, wait_until="networkidle", timeout=180_000)
    pg.get_by_role("tab", name="Despensa").wait_for(timeout=180_000)
    espera(pg)
    yield "o app abre", sem_excecao()

    pg.get_by_role("button", name="Carregar exemplo").click()
    espera(pg)
    captura("1-despensa")
    yield "botões da despensa não ficam cortados", not pg.evaluate("""() =>
        [...document.querySelectorAll('button')].filter(b => ['Usei', 'Descartei'].includes(b.innerText.trim())
            || b.innerText.includes('…')).some(b => [b, ...b.querySelectorAll('*')]
            .some(e => e.scrollWidth > e.clientWidth + 1 && e.clientWidth > 0))""")
    yield "singular certo em 'vence em 1 dia'", pg.get_by_text("vence em 1 dias").count() == 0
    aba("Receitas")
    pg.get_by_role("button", name="Sugerir receitas").click()
    espera(pg)
    captura("2-receitas")
    yield "sugestões com fonte", sem_excecao() and pg.locator("a[href*='wikibooks']").count() > 0
    yield "quem usa o app não vê termos técnicos", not any(
        t in pg.inner_text("body") for t in ("LLM", "RAG", "zd-", "similaridade", "Roteador"))

    aba("Câmera")
    yield "a webcam fica desligada até a pessoa escolher", pg.locator('[data-testid="stCameraInput"]').count() == 0
    pg.get_by_text("Tirar foto", exact=True).click()
    espera(pg)
    pg.wait_for_function("() => { const v = document.querySelector('video'); return v && v.videoWidth > 0 }",
                         timeout=30_000)
    pg.wait_for_timeout(1500)
    pg.locator('[data-testid="stCameraInput"] button').filter(has_text="Take Photo").click()
    espera(pg)
    pg.get_by_label("Qual é o alimento?").fill("abacate")
    pg.keyboard.press("Tab")
    espera(pg)
    pg.get_by_role("button", name="Analisar frescor").click()
    espera(pg)
    pg.get_by_text("Certeza da análise").scroll_into_view_if_needed()
    captura("3-camera")
    yield "foto da webcam é analisada", sem_excecao() and pg.get_by_text("Certeza da análise").count() > 0

    adicionar = pg.get_by_role("button", name="Adicionar à despensa")
    if adicionar.count():  # foto vista como imprópria não tem este botão
        adicionar.first.click()
        espera(pg)
    pg.get_by_role("button", name="Estava fresco").click()
    espera(pg)
    yield "a correção é registrada", pg.get_by_text("sua resposta foi registrada").count() > 0

    aba("Dúvidas")
    pg.get_by_label("Sua pergunta").fill("como guardar alface para não murchar?")
    pg.get_by_role("button", name="Perguntar").click()
    espera(pg)
    captura("4-duvidas")
    yield "pergunta respondida com a página citada", sem_excecao() and pg.get_by_text("p. ").count() > 0

    pg.set_viewport_size({"width": 390, "height": 844})
    aba("Despensa")
    captura("5-celular")
    yield "em tela de celular não há rolagem lateral", not pg.evaluate(
        "() => document.documentElement.scrollWidth > window.innerWidth + 2")

    pg.set_viewport_size({"width": 1280, "height": 900})
    pg.goto(f"{URL}/?tecnico=1", wait_until="networkidle", timeout=180_000)
    espera(pg)
    aba("Monitoramento")
    captura("6-modo-tecnico")
    yield "modo técnico mostra o monitoramento", sem_excecao() and pg.get_by_text("Modelos em produção").count() > 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--foto", type=Path, help="foto usada como webcam")
    ap.add_argument("--telas", type=Path, help="pasta onde salvar as capturas")
    args = ap.parse_args()
    foto = args.foto or RAIZ / "data" / "freshness_samples" / "fresco" / "abacate_fresco_1.jpg"
    if args.telas:
        args.telas.mkdir(parents=True, exist_ok=True)
    falhas = 0
    with tempfile.TemporaryDirectory() as tmp:
        pasta = Path(tmp)
        video_da_foto(foto, pasta / "camera.y4m")
        app = subir_app(pasta)
        try:
            with sync_playwright() as p:
                navegador = p.chromium.launch(args=[
                    "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
                    f"--use-file-for-fake-video-capture={pasta / 'camera.y4m'}"])
                pg = navegador.new_context(viewport={"width": 1280, "height": 900}, permissions=["camera"],
                                           locale="pt-BR").new_page()
                erros_js: list[str] = []
                pg.on("pageerror", lambda e: erros_js.append(str(e)))
                try:
                    for nome, ok in passos(pg, args.telas):
                        print(f"{'ok   ' if ok else 'FALHA'} {nome}", flush=True)
                        falhas += not ok
                except Exception as e:  # noqa: BLE001 - passo travado vira falha com a mensagem
                    print(f"FALHA o teste parou: {str(e).splitlines()[0]}")
                    falhas += 1
                print(f"{'ok   ' if not erros_js else 'FALHA'} sem erros de JavaScript")
                falhas += bool(erros_js)
                navegador.close()
        finally:
            app.terminate()
            app.wait(timeout=20)
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
