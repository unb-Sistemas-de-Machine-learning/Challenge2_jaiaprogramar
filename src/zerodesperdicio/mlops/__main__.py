"""Comandos de terminal do registro: `python -m zerodesperdicio.mlops promote|rollback|status|uri|registrar-frescor|retreinar|
    avaliar-explicacao|conferir-relatorios`.

Códigos de saída: 0 sucesso, 1 promoção recusada pelo portão, 2 erro (mensagem em stderr).
"""
from __future__ import annotations

import argparse
import getpass
import subprocess
import sys

from zerodesperdicio.mlops import frescor, registry
from zerodesperdicio.mlops.gates import load_gates
from zerodesperdicio.mlops.registry import RegistryError


def default_by() -> str:
    """Quem fez a ação: `git config user.name`; se falhar ou vier vazio, o usuário do sistema."""
    try:
        out = subprocess.run(
            ["git", "config", "user.name"], capture_output=True, text=True, timeout=5, check=True,
        )
        name = out.stdout.strip()
        if name:
            return name
    except Exception:
        pass
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return "desconhecido"


def _author(args: argparse.Namespace) -> str:
    return (args.por or "").strip() or default_by()


def _positive_int(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"não é um número inteiro: {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError("a versão deve ser um inteiro maior ou igual a 1")
    return n


def _nonempty(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("valor obrigatório")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m zerodesperdicio.mlops")
    sub = parser.add_subparsers(dest="comando", required=True)

    p = sub.add_parser("promote", help="promove uma versão para produção, passando pelo portão")
    p.add_argument("--model", required=True, type=_nonempty)
    p.add_argument("--version", required=True, type=_positive_int)
    p.add_argument("--motivo", default="")
    p.add_argument("--por", default=None)
    p.add_argument("--conjunto-novo", action="store_true",
                   help="o conjunto de avaliação mudou: vale só os limites absolutos (exige --motivo)")

    r = sub.add_parser("rollback", help="volta a produção para outra versão, com motivo")
    r.add_argument("--model", required=True, type=_nonempty)
    r.add_argument("--version", required=True, type=_positive_int)
    r.add_argument("--motivo", required=True)
    r.add_argument("--por", default=None)

    sub.add_parser("status", help="mostra a versão em produção de cada modelo")
    sub.add_parser("uri", help="mostra o endereço do registro (o mesmo usado por promote, rollback e status)")

    f = sub.add_parser("registrar-frescor", help="registra o último treino de visão como candidata de zd-frescor")
    f.add_argument("--relatorio", default="reports/vision_eval.json")
    f.add_argument("--modelo", default="models/freshness_classifier.joblib")

    t = sub.add_parser("retreinar", help="treina o frescor com a base do DVC, registra e tenta promover")
    t.add_argument("--so-registrar", action="store_true", help="registra a candidata sem tentar promover")
    t.add_argument("--tres-classes", action="store_true",
                   help="treina fresco / passando / estragado (o padrão são 2 classes)")
    t.add_argument("--por", default=None)

    sub.add_parser("avaliar-explicacao", help="avalia o LLM nas despensas fixas e registra a candidata")
    rs = sub.add_parser("restaurar", help="recria as versões em produção a partir dos relatórios e do dvc pull")
    rs.add_argument("--por", default=None)
    sub.add_parser("conferir-relatorios", help="portão de métricas sobre os relatórios versionados (CI)")
    return parser


def _promote(args: argparse.Namespace) -> int:
    result = registry.promote(
        args.model, args.version, by=_author(args), reason=args.motivo, new_set=args.conjunto_novo
    )
    print("APROVADO" if result.aprovado else "RECUSADO")
    for reason in result.razoes:
        print(reason)
    return 0 if result.aprovado else 1


def _rollback(args: argparse.Namespace) -> int:
    current = registry.production(args.model)
    if current is not None and current.version == args.version:
        print(f"{args.model}: v{args.version} já estava em produção; nada a fazer")
        return 0
    registry.rollback(args.model, args.version, by=_author(args), reason=args.motivo)
    print(f"{args.model}: producao = v{args.version} (volta atrás registrada)")
    return 0


def _status(_args: argparse.Namespace) -> int:
    for model, spec in load_gates().items():
        prod = registry.production(model)
        if prod is None:
            print(f"{model}: nenhuma versão em produção")
            continue
        names = sorted({*spec.minimos, *spec.maximos})
        metrics = ", ".join(f"{n}={prod.metrics[n]:.3f}" for n in names if n in prod.metrics)
        print(f"{model}: producao = v{prod.version} ({metrics})")
    return 0


def _uri(_args: argparse.Namespace) -> int:
    print(registry.tracking_uri())
    return 0


def _registrar_frescor(args: argparse.Namespace) -> int:
    v = frescor.register_candidate(args.relatorio, args.modelo)
    m = v.metrics
    print(f"{v.model}: candidata v{v.version} registrada "
          f"(f1_macro={m['f1_macro']:.3f}, recall_estragado={m['recall_estragado']:.3f})")
    print(f"Para colocar em produção: make promote MODEL={v.model} VERSION={v.version}")
    return 0


def _retreinar(args: argparse.Namespace) -> int:
    from zerodesperdicio.mlops import retreino  # sklearn só quando for treinar

    caminhos = retreino.caminhos_padrao()
    retreino.treinar(**caminhos, tres_classes=args.tres_classes)
    v = frescor.register_candidate(caminhos["saida_relatorio"], caminhos["saida_modelo"])
    print(f"{v.model}: candidata v{v.version} registrada (f1_macro={v.metrics['f1_macro']:.3f}, "
          f"recall_estragado={v.metrics['recall_estragado']:.3f})")
    if args.so_registrar:
        return 0
    result = registry.promote(v.model, v.version, by=_author(args), reason="retreino")
    print("APROVADO" if result.aprovado else "RECUSADO")
    for reason in result.razoes:
        print(reason)
    return 0 if result.aprovado else 1


def _avaliar_explicacao(_args: argparse.Namespace) -> int:
    from zerodesperdicio.mlops import explicacao

    v = explicacao.registrar_candidata()
    print(f"{v.model}: candidata v{v.version} registrada (citacoes_validas={v.metrics['citacoes_validas']:.3f}, "
          f"afirmacoes_seguro={v.metrics['afirmacoes_seguro']:.0f})")
    print(f"Para colocar em produção: make promote MODEL={v.model} VERSION={v.version}")
    return 0


def _conferir_relatorios(_args: argparse.Namespace) -> int:
    from zerodesperdicio.mlops import relatorios

    resultados = relatorios.conferir()
    for modelo, result in resultados.items():
        print(f"{modelo}: {'APROVADO' if result.aprovado else 'RECUSADO'}")
        for reason in result.razoes:
            print(f"  {reason}")
    return 0 if all(r.aprovado for r in resultados.values()) else 1


def _restaurar(args: argparse.Namespace) -> int:
    from zerodesperdicio.mlops import restaurar

    resultado = restaurar.restaurar(by=_author(args))
    for modelo, texto in resultado.items():
        print(f"{modelo}: {texto}")
    return 0 if all(t.startswith(("produção", "já tem")) for t in resultado.values()) else 1


_COMMANDS = {"restaurar": _restaurar, "promote": _promote, "rollback": _rollback, "status": _status, "uri": _uri,
             "registrar-frescor": _registrar_frescor, "retreinar": _retreinar,
             "avaliar-explicacao": _avaliar_explicacao, "conferir-relatorios": _conferir_relatorios}


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        return _COMMANDS[args.comando](args)
    except (RegistryError, ValueError, OSError) as e:
        print(f"Erro: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
