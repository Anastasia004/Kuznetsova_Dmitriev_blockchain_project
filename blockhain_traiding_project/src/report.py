"""Сборка пятистраничного PDF; все числа берутся из результатов backtest."""
import json
from xml.sax.saxutils import escape

import pandas as pd
from matplotlib import font_manager
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

from src.data import ROOT


def build_report():
    for name, weight in [("DejaVu", "normal"), ("DejaVuBold", "bold")]:
        pdfmetrics.registerFont(TTFont(name, font_manager.findfont(font_manager.FontProperties(family="DejaVu Sans", weight=weight))))
    pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVuBold", italic="DejaVu", boldItalic="DejaVuBold")
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyRU", fontName="DejaVu", fontSize=9, leading=12.8, spaceAfter=7))
    styles.add(ParagraphStyle(name="HeadingRU", fontName="DejaVuBold", fontSize=13, leading=17, spaceBefore=8, spaceAfter=8, textColor=colors.HexColor("#166c82")))
    styles.add(ParagraphStyle(name="TitleRU", fontName="DejaVuBold", fontSize=20, leading=26, spaceAfter=12, textColor=colors.HexColor("#17384c")))
    styles.add(ParagraphStyle(name="SmallRU", fontName="DejaVu", fontSize=7.6, leading=10.4, spaceAfter=5))
    styles.add(ParagraphStyle(name="CellRU", fontName="DejaVu", fontSize=7.7, leading=10))
    styles.add(ParagraphStyle(name="FormulaRU", fontName="DejaVu", fontSize=10, leading=16, alignment=TA_CENTER, spaceAfter=7))
    story = []

    def p(text, style="BodyRU"):
        story.append(Paragraph(text, styles[style]))

    def heading(text):
        p(text, "HeadingRU")

    def table(rows, widths):
        data = [[Paragraph(escape(str(cell)), styles["CellRU"]) for cell in row] for row in rows]
        item = Table(data, colWidths=widths, hAlign="LEFT", repeatRows=1)
        item.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8f0f3")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.HexColor("#91adb9")),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f7f8")])]))
        story.append(item)
        story.append(Spacer(1, 8))

    def picture(name, height):
        story.append(Image(str(ROOT / f"reports/figures/{name}.png"), width=490, height=height))

    def page():
        story.append(PageBreak())

    summary = pd.read_csv(ROOT / "results/metrics.csv")
    test = summary.loc[summary.period == "test"].set_index("strategy")
    calibration = pd.read_csv(ROOT / "results/calibration.csv")
    sensitivity = pd.read_csv(ROOT / "results/cost_sensitivity.csv")
    meta = json.loads((ROOT / "results/run.json").read_text())
    config = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
    quality = json.loads((ROOT / "data/quality.json").read_text())
    width = meta["selected_half_width"]
    params = meta["params"]
    alpha = params["alpha"]
    capital = f"{params['capital']:,.0f}".replace(",", " ")
    test_dates = " — ".join(pd.Timestamp(meta[key]).strftime("%d.%m.%Y %H:%M") for key in ["test_start", "test_end"])
    train_dates = " — ".join(pd.Timestamp(meta[key]).strftime("%d.%m.%Y %H:%M") for key in ["train_start", "train_end"])
    band, static, lending = (test.loc[x] for x in ["band", "static", "lending"])
    fmt = lambda x: f"{x:.2f}"

    p("Basis trading BTC:<br/>управление залогом", "TitleRU")
    p("BTCUSDT · историческая проверка за 2024 год", "SmallRU")
    heading("1. Задача и источник дохода")
    p("Рассматривается парная стратегия: спотовая покупка BTC и равный по количеству BTC шорт бессрочного фьючерса. При положительном funding шорт получает платежи. Рост спота компенсирует убыток шорта, но деньги спотовой ноги не становятся автоматически залогом фьючерсного счёта: поэтому даже хеджированную пару можно ликвидировать.")
    p("Проверяется, как ребалансировка залога влияет на доходность и риск ликвидации. При выходе доли залога из коридора обе позиции закрываются и открываются заново. Для сравнения используются статическая пара с теми же начальными позициями и депозит USDC по историческим базовым ставкам Aave V3. Торговые позиции моделируются на биржевых данных Binance.")
    p(f"На тестовом периоде {test_dates} UTC стратегия с коридором дала {fmt(band.return_pct)}% после издержек, максимальная просадка — {fmt(band.max_drawdown_pct)}%, ликвидаций — {int(band.liquidations)}. Статическая пара дала {fmt(static.return_pct)}%, модель депозита Aave — {fmt(lending.return_pct)}%.")
    heading("2. Формальная модель")
    p(f"Обозначения: S — цена spot, F — mark price perpetual, q ≥ 0 — BTC на споте, h = −q — размер шорта, E — стоимость perp-счёта с нереализованным PnL и funding; V = qS + E — капитал. Все суммы выражены в условных долларах: USDT и USDC принимаются равными $1. Начальный капитал D = ${capital}; целевая доля залога α* = {alpha:.2f}.")
    p("E<sub>t</sub> = M + h(F<sub>t</sub> − F<sub>entry</sub>) − Σ hF<sub>k</sub>r<sub>k</sub> − C<sub>perp</sub>", "FormulaRU")
    p("V<sub>t</sub> = qS<sub>t</sub> + E<sub>t</sub>, α<sub>t</sub> = E<sub>t</sub> / V<sub>t</sub>", "FormulaRU")
    p("При открытии после gas сумма α*V идёт в маржу, остаток — на spot; фактически полученное после издержек количество BTC точно хеджируется шортом. После каждой пересборки h = −q. При разных S и F остаётся риск изменения базиса: ценовая составляющая ΔV = q(ΔS − ΔF). Доходность не гарантирована при отрицательном funding.")
    p(f"Решение на каждом часовом шаге: если |α − {alpha:.2f}| &gt; w, пересобрать пару. Выбрано w = {width:.2f}, коридор [{alpha-width:.2f}; {alpha+width:.2f}]. Ограничение маржи: E &gt; {params['maintenance']:.2f}|h|F; при нарушении счёт perpetual обнуляется по консервативному правилу SimplePerp. После ликвидации остаток spot продаётся, торговля прекращается без повторного внесения капитала.")
    page()

    heading("3. Данные и очистка")
    table([
        ["Ряд", "Источник и использование"],
        ["BTCUSDT spot, 1h", "Официальные месячные ZIP Binance Public Data; open — цена исполнения, часовая сетка UTC."],
        ["BTCUSDT perpetual, 1h", "Архив markPriceKlines Binance USD-M: open для PnL; high предыдущего часа только для проверки ликвидации."],
        ["Funding, 8h", "Архив fundingRate Binance: фактическая ставка last_funding_rate на расчётную выплату, не годовая ставка."],
        ["USDC supply APY", "DeFiLlama, Aave V3 Ethereum, pool aa70268e-4b52-42bf-a116-608b370f9501; только apyBase, без rewards."]
    ], [135, 355])
    p(f"Выборка: 01.01.2024 00:00 — 31.12.2024 23:00 UTC. Проверено {quality['hourly_rows']} часовых строк и {quality['funding_events']} funding-событий; пропусков в ценах нет. В выборке {quality['negative_funding_events']} событий с отрицательным funding. Перед расчётом проверяются дубликаты, временная сетка и положительность цен; при ошибке данных выполнение останавливается.")
    p("Временные метки funding отклоняются от расчётного часа на миллисекунды. Они округлены до ближайшего часа после проверки отклонения ≤5 секунд. Между расчётными событиями ставка начисления равна нулю. Первая выплата каждого независимого бэктеста не начисляется, поскольку позиции открываются после расчётного события.")
    p(f"Дневная APY Aave используется с задержкой: для (t−1,t] берётся последняя ставка, опубликованная не позднее t−1. Часовая ставка равна (1 + APY/100)<super>1/8760</super> − 1. Максимальный возраст фактически использованной ставки — {quality['max_lending_rate_age_hours']:.1f} часа; при разрыве &gt;72 часов расчёт остановится. Это аппроксимация начислений Aave по агрегированным ставкам, а не точная реплика liquidity index.")
    picture("market", 245)
    p("Рис. 1. Рыночные условия отложенного периода. Ставки и mark prices принадлежат Binance; сами стратегии моделируются в Fractal. История Aave сохранена отдельным исходным JSON. В data/manifest.json записаны URL, время загрузки и SHA256; для ZIP при загрузке также проверены опубликованные Binance CHECKSUM.", "SmallRU")
    page()

    heading("4. Бэктест и калибровка")
    p("Расчёт выполнен в fractal-defi 1.4.0. Сущности SimpleSpotExchange, SimplePerpEntity и SimpleLendingEntity описывают спот, фьючерсный счёт и депозит. Решения стратегии передаются движку через ActionToTake, а BaseStrategy.run сохраняет состояния и сделки. ConservativePerp добавляет проверку ликвидации внутри часа. Переводы между счетами не меняют суммарный капитал.")
    p("Порядок часа: (1) проверить пересечение ликвидационной цены шорта максимумом завершившегося часа; (2) обновить mark price, начислить funding существующей позиции и проверить маржу; (3) по текущей доле залога принять решение; (4) выполнить действия по наблюдаемым ценам с издержками. High текущего, ещё не завершившегося часа для решения не используется. При ликвидации весь счёт perpetual теряется; точная цена и остаточная выплата при ликвидации не моделируются.")
    table([
        ["Предположение", "Значение"],
        ["Spot", f"Комиссия {config['spot_fee']*10000:g} bps + проскальзывание {config['slippage']*10000:g} bps на каждую покупку/продажу."],
        ["Perpetual", f"Комиссия {config['perp_fee']*10000:g} bps + проскальзывание {config['slippage']*10000:g} bps на каждый изменённый номинал."],
        ["Gas / операция", f"${params['gas']:g} на открытие, полную пересборку пары или финальное закрытие; lending — ${params['gas']:g} при входе и выходе. Это сценарная оценка."],
        ["Исполнение", "Нулевой временной лаг, market execution; весь объём доступен. Funding на mark, заём отсутствует, свободная маржа процентов не приносит."],
        ["Завершение", "Обе ноги закрываются на последнем шаге с комиссиями. После ликвидации капитал остаётся в cash до конца периода."]
    ], [125, 365])
    p(f"Период калибровки: {train_dates} UTC. Тестовый период: {test_dates} UTC, начальный капитал каждого варианта — ${capital}. Проверяются {len(calibration)} ширины коридора. Выбирается вариант с наибольшей чистой прибылью на периоде калибровки при отсутствии ликвидаций и просадке ≤5%; при равенстве — более узкий коридор. Целевая доля α={alpha:.2f}. Параметры заданы в config.json, критерий выбора — в src/analysis.py.")
    table([["w", "Train return, %", "Max DD, %", "Reset", "Liq."]] + [
        [f"{r.half_width:.2f}", fmt(r.return_pct), fmt(r.max_drawdown_pct), int(r.rebalances), int(r.liquidations)]
        for r in calibration.itertuples()], [55, 130, 120, 90, 95])
    p(f"Выбрана ширина w={width:.2f}. Статическая пара использует те же начальные позиции, данные и издержки, но не ребалансируется при изменении доли залога. Параметры обоих вариантов фиксируются до начала тестового периода.")
    p("При ребалансировке обе позиции полностью закрываются и открываются заново. Расходы такого подхода выше, чем при частичном изменении позиции; их влияние оценивается отдельным расчётом чувствительности.")
    page()

    heading("5. Результаты на отложенном периоде")
    table([["Стратегия", "Return %", "Год. %", "Max DD %", "Sharpe 0", "Reset / Liq"]] + [
        [name, fmt(row.return_pct), fmt(row.annualized_pct), fmt(row.max_drawdown_pct),
         fmt(row.sharpe_zero), f"{int(row.rebalances)} / {int(row.liquidations)}"]
        for name, row in [("Коридор", band), ("Статика", static), ("Aave USDC", lending)]],
        [100, 75, 75, 85, 75, 80])
    table([["Стратегия", "Net PnL, $", "Funding, $", "Все расходы, $", "Оборот / D"]] + [
        [name, fmt(row.net_pnl), fmt(row.funding_received), fmt(row.total_costs), fmt(row.turnover_initial_capital)]
        for name, row in [("Коридор", band), ("Статика", static), ("Aave USDC", lending)]], [100, 95, 95, 110, 90])
    picture("test_performance", 275)
    p("Рис. 2. Стоимость портфеля после исполнения действий и просадка на test. В начальную доходность входят расходы открытия; финальная стоимость включает расходы закрытия.", "SmallRU")
    p("Доходность = V<sub>end</sub>/D − 1; net PnL = V<sub>end</sub> − D. Годовая доходность — геометрическая экстраполяция на 365 дней по фактической длительности (не прогноз). Max DD — максимальное падение от предыдущего пика, включая начальный D. Sharpe 0 = √365 · mean(r<sub>day</sub>)/std(r<sub>day</sub>), нулевая целевая ставка; Aave не принимается безрисковым активом. Оборот = сумма номиналов spot и perp сделок / D; расходы = комиссии + модельное проскальзывание + gas.")
    p(f"Разность доходностей коридор–статика: {band.return_pct-static.return_pct:+.2f} п.п.; коридор–lending: {band.return_pct-lending.return_pct:+.2f} п.п. Сравнение включает только одну монету и один отложенный отрезок. Высокий Sharpe модели lending отражает сглаженную APY и не учитывает риск смарт-контракта или потери привязки USDC.")
    page()

    heading("6. Устойчивость, ограничения и вывод")
    picture("collateral", 145)
    p("Рис. 3. Доля perp-счёта в капитале; пунктир — целевое значение и выбранные границы. Финальное закрытие исключено из графика доли залога.", "SmallRU")
    table([["Множитель всех издержек", "Test return, %", "Max DD, %", "Reset / Liq"]] + [
        [f"×{r.cost_multiplier:g}", fmt(r.return_pct), fmt(r.max_drawdown_pct), f"{int(r.rebalances)} / {int(r.liquidations)}"]
        for r in sensitivity.itertuples()], [170, 115, 105, 100])
    doubled_cost_return = float(sensitivity.loc[sensitivity.cost_multiplier == 2, 'return_pct'].iloc[0])
    p(f"При удвоении всех издержек доходность стратегии снизилась с {fmt(band.return_pct)}% до {fmt(doubled_cost_return)}%. Во всех расчётах использована одна ширина коридора, без повторного подбора. На тестовом периоде управление залогом позволило избежать ликвидации, но доходность осталась ниже модели депозита Aave.")
    p(f"Ограничения: Binance — CEX-прокси; onchain базис, funding, комиссии и ликвидационные правила иные. MMR={params['maintenance']*100:g}% — учебное предположение; полное обнуление perp-счёта консервативно. Mark служит ценой исполнения вместо стакана. Ликвидация по high предыдущего часа снижает ошибку редкой сетки, но не восстанавливает тики и точный порядок внутрисвечных событий. Нет задержек мостов, MEV, глубины стакана, сбоев сети, отвязки stablecoin или рисков смарт-контрактов. Gas и slippage сценарные, не наблюдаемые. Aave APY сглажена агрегатором; один исторический test не доказывает устойчивость результата.")
    heading("Данные и программные инструменты")
    p('[1] <link href="https://github.com/Logarithm-Labs/fractal-defi">Fractal: библиотека для бэктестинга</link>, v1.4.0, BSD-3-Clause.<br/>'
      '[2] <link href="https://github.com/binance/binance-public-data">Binance Public Data: архивы, схема и CHECKSUM</link>.<br/>'
      f'[3] <link href="https://defillama.com/yields/pool/{POOL_ID}">DeFiLlama: Aave V3 Ethereum USDC</link>; сохранённый chart API и SHA256 — data/manifest.json.', "SmallRU")

    def footer(canvas, doc):
        canvas.setStrokeColor(colors.HexColor("#cbd7dd"))
        canvas.line(48, 36, A4[0] - 48, 36)
        canvas.setFont("DejaVu", 7.5)
        canvas.setFillColor(colors.HexColor("#596c77"))
        canvas.drawString(48, 23, "BTC basis trading · 2024")
        canvas.drawRightString(A4[0] - 48, 23, str(doc.page))

    document = SimpleDocTemplate(str(ROOT / "reports/whitepaper.pdf"), pagesize=A4,
        rightMargin=48, leftMargin=48, topMargin=42, bottomMargin=49,
        title="Basis trading BTC: управление залогом", author="")
    document.build(story, onFirstPage=footer, onLaterPages=footer)


POOL_ID = "aa70268e-4b52-42bf-a116-608b370f9501"

if __name__ == "__main__":
    build_report()
