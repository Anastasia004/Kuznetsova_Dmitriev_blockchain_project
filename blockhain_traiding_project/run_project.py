"""Одна команда для повторения расчётов по уже сохранённым данным."""
import argparse
import json

from src.data import ROOT, download, load_market, prepare


def main():
    parser = argparse.ArgumentParser(description="Бэктест BTC basis trading")
    parser.add_argument("--download", action="store_true", help="скачать недостающие архивы и подготовить CSV")
    parser.add_argument("--prepare", action="store_true", help="заново собрать CSV из сохранённых оригиналов")
    parser.add_argument("--skip-report", action="store_true", help="не собирать PDF")
    args = parser.parse_args()
    if args.download:
        download()
    if args.download or args.prepare:
        prepare()
    if not (ROOT / "data/processed/market_2024.csv").exists():
        parser.error("Нет данных. Запустите python run_project.py --download")
    from src.analysis import run_analysis
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    summary, metadata = run_analysis(load_market(), config)
    print(summary[["period", "strategy", "return_pct", "max_drawdown_pct", "liquidations"]].to_string(index=False))
    print("Selected half-width:", metadata["selected_half_width"])
    if not args.skip_report:
        from src.report import build_report
        build_report()
        print("Report:", ROOT / "reports/whitepaper.pdf")


if __name__ == "__main__":
    main()
