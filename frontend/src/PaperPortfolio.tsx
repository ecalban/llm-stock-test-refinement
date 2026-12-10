import { useEffect, useMemo, useState } from 'react'
import { api, ApiError, dateLabel, errorText, money, number, percent, signalLabels, signalTone, ticker } from './api'
import { StockDevelopments } from './StockDevelopments'
import { paperPost } from './paperSession'
import { Button, Card, CardHead, Icon, Notice, Pill, Select, StatCard } from './ui'

type Model = { id: string; name: string; available: boolean }
type Stock = { symbol: string; ticker: string; name: string; has_local_history: boolean }
type Quote = { symbol: string; price: number; as_of: string; source: string; stale: boolean; delayed?: boolean; message: string | null }
type PortfolioValue = {
  initial_cash: number; shares: number; entry_price: number; entry_as_of: string
  gross_position_value: number; cash: number; entry_commission_and_slippage: number
  position_value: number; total_value: number; profit_loss: number; return_pct: number
  quote: Quote
}
type DailyPoint = { date?: string; valuation_date?: string; equity: number }
type Comparison = {
  model: string; model_name: string; market_factors: boolean
  accuracy: number | null; majority_accuracy: number | null; macro_f1: number | null
  total_return: number | null; sharpe_ratio: number | null; max_drawdown: number | null
  closed_trade_count: number
}
type Simulation = {
  id: string; created_at: string; symbol: string; name: string; model: string; model_name: string
  with_market_factors: boolean; start: string; end: string; initial_cash: number; data_as_of: string
  quote: Quote; portfolio: PortfolioValue
  signal: { date: string; action: 'buy' | 'hold' | 'sell'; prob_buy: number; prob_hold: number
    prob_sell: number; target_session: string; accuracy: number | null; majority_accuracy: number | null
    calendar_confirmed?: boolean; calendar_note?: string | null; stale?: boolean; warning?: string | null
    provisional?: boolean; as_of?: string }
  backtest: { metrics: { total_return: number; sharpe_ratio: number; max_drawdown: number
    closed_trade_count: number; win_rate: number | null; total_cost: number }; daily: DailyPoint[] }
  classification_metrics: { accuracy: number | null; majority_accuracy: number | null; macro_f1: number | null; samples: number; pending: number }
  comparison: Comparison[]
  market_events: { key: string; name: string; symbol: string; as_of: string; last_close: number; stale: boolean; change: number | null }[]
  disclaimer: string
}
type SavedSimulation = Pick<Simulation, 'id' | 'created_at' | 'symbol' | 'name' | 'model_name' | 'start' | 'end'> & {
  backtest: { metrics: { total_return: number } }
}

function localDate(value: Date) {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone: 'Europe/Istanbul', year: 'numeric', month: '2-digit', day: '2-digit',
  }).formatToParts(value)
  const part = (type: string) => parts.find(item => item.type === type)?.value ?? '01'
  return `${part('year')}-${part('month')}-${part('day')}`
}

function timestamp(value: string) {
  return new Intl.DateTimeFormat('tr-TR', {
    timeZone: 'Europe/Istanbul', dateStyle: 'short', timeStyle: 'short',
  }).format(new Date(value))
}

function EquityCurve({ points }: { points: DailyPoint[] }) {
  const values = points.map(point => point.equity).filter(Number.isFinite)
  const line = useMemo(() => {
    if (values.length < 2) return ''
    const min = Math.min(...values)
    const max = Math.max(...values)
    const span = max - min || 1
    return values.map((value, index) => {
      const x = 8 + index / (values.length - 1) * 984
      const y = 178 - (value - min) / span * 160
      return `${x.toFixed(1)},${y.toFixed(1)}`
    }).join(' ')
  }, [points])
  return <div className="paper-chart" role="img" aria-label="Backtest sermaye eğrisi">
    <svg viewBox="0 0 1000 190" preserveAspectRatio="none" aria-hidden="true">
      <line x1="8" y1="18" x2="992" y2="18"/><line x1="8" y1="98" x2="992" y2="98"/><line x1="8" y1="178" x2="992" y2="178"/>
      {line && <polyline points={line}/>}
    </svg>
    {points.length > 1 && <div className="paper-chart-dates"><span>{dateLabel(points[0].valuation_date ?? points[0].date)}</span><span>{dateLabel(points.at(-1)?.valuation_date ?? points.at(-1)?.date)}</span></div>}
    {points.length < 2 && <p className="empty-state">Bu tarih aralığında çizilecek yeterli backtest verisi yok.</p>}
  </div>
}

export function PaperPortfolio({ onSessionExpired }: { onSessionExpired: () => void }) {
  const [stocks, setStocks] = useState<Stock[]>([])
  const [models, setModels] = useState<Model[]>([])
  const [history, setHistory] = useState<SavedSimulation[]>([])
  const [symbol, setSymbol] = useState('')
  const [search, setSearch] = useState('')
  const [model, setModel] = useState('logistic_signal')
  const [initialCash, setInitialCash] = useState('100000')
  const [withFactors, setWithFactors] = useState(true)
  const [start, setStart] = useState(() => {
    const earlier = new Date(Date.now() - 365 * 24 * 60 * 60 * 1000)
    return localDate(earlier)
  })
  const [end, setEnd] = useState(() => localDate(new Date()))
  const [active, setActive] = useState<Simulation | null>(null)
  const [loading, setLoading] = useState(true)
  const [running, setRunning] = useState(false)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')

  const handleError = (failure: unknown) => {
    if (failure instanceof ApiError && failure.status === 401) onSessionExpired()
    else setError(errorText(failure))
  }

  const selectedStock = stocks.find(item => item.symbol === symbol)
  const query = search.trim().toLocaleLowerCase('tr-TR')
  const matchingStocks = stocks.filter(stock =>
    `${stock.name} ${stock.ticker}`.toLocaleLowerCase('tr-TR').includes(query)
    || stock.ticker.toLowerCase().includes(search.trim().toLowerCase()),
  )

  const loadHistory = async () => {
    try { setHistory((await api<{ items: SavedSimulation[] }>('/paper/simulations')).items) }
    catch (failure) { handleError(failure) }
  }

  useEffect(() => {
    let mounted = true
    Promise.all([
      api<{ items: Stock[] }>('/paper/stocks'),
      api<{ items: Model[] }>('/paper/models'),
      api<{ items: SavedSimulation[] }>('/paper/simulations'),
    ]).then(([catalog, modelList, saved]) => {
      if (!mounted) return
      setStocks(catalog.items)
      setModels(modelList.items)
      setHistory(saved.items)
      setSymbol(current => current || catalog.items[0]?.symbol || '')
    }).catch(failure => { if (mounted) handleError(failure) })
      .finally(() => { if (mounted) setLoading(false) })
    return () => { mounted = false }
  }, [])

  useEffect(() => {
    if (!active?.id) return
    const id = active.id
    const refresh = () => api<Simulation>(`/paper/simulations/${id}`)
      .then(result => setActive(current => current?.id === id ? result : current))
      .catch(handleError)
    const timer = window.setInterval(refresh, 60_000)
    return () => window.clearInterval(timer)
  }, [active?.id])

  const run = async () => {
    if (!selectedStock) return
    setError(''); setNotice(''); setRunning(true)
    try {
      let simulationStart = start
      if (!selectedStock.has_local_history) {
        setNotice(`${selectedStock.name} için günlük veriler Yahoo Finance’tan indiriliyor…`)
        const prepared = await paperPost<{ first_date: string; as_of: string }>(
          `/paper/stocks/${encodeURIComponent(selectedStock.ticker)}/prepare`,
        )
        setStocks(current => current.map(item => item.symbol === selectedStock.symbol
          ? { ...item, has_local_history: true } : item))
        if (start > prepared.as_of) {
          simulationStart = prepared.first_date
          setStart(simulationStart)
        }
      }
      const result = await paperPost<Simulation>('/paper/simulations', {
        symbol, model, start: simulationStart, end, initial_cash: Number(initialCash),
        with_market_factors: withFactors, train_size: 252, test_size: 21,
        commission_bps: 10, slippage_bps: 5,
      })
      setActive(result)
      setNotice('Simülasyon yerel veritabanına kaydedildi.')
      await loadHistory()
    } catch (failure) { handleError(failure) }
    finally { setRunning(false) }
  }

  const openSaved = async (id: string) => {
    setError('')
    try { setActive(await api<Simulation>(`/paper/simulations/${id}`)) }
    catch (failure) { handleError(failure) }
  }

  const action = active?.signal.action
  return <div className="screen-stack paper-page">
    <div className="paper-disclaimer"><Icon name="info" size={16}/>
      <span>Yalnızca sanal portföy ve geçmiş fiyat simülasyonudur. Yatırım tavsiyesi değildir.</span>
    </div>

    <Card className="paper-form-card">
      <CardHead title="Sanal portföy ve model karşılaştırması"
        sub="BIST 30 üyeliği 04.12.2026 tarihli Borsa İstanbul CSV’sine göre sabitlenmiştir."/>
      <div className="paper-form-grid">
        <label className="field"><span className="field-label">Hisse ara</span>
          <input type="search" value={search} onChange={event => setSearch(event.target.value)}
            placeholder="Sembol veya şirket adı"/>
        </label>
        <Select label="BIST 30 hissesi" value={matchingStocks.some(stock => stock.symbol === symbol) ? symbol : ''} onChange={setSymbol}>
          <option value="" disabled>{matchingStocks.length ? 'Hisse seçin' : 'Eşleşen hisse yok'}</option>
          {matchingStocks.map(stock => <option key={stock.symbol} value={stock.symbol}>
            {stock.name} · {stock.ticker}{stock.has_local_history ? '' : ' · veri hazırlanacak'}
          </option>)}
        </Select>
        <Select label="Tahmin modeli" value={model} onChange={setModel}>
          {models.map(item => <option key={item.id} value={item.id} disabled={!item.available}>{item.name}</option>)}
        </Select>
        <label className="field"><span className="field-label">Sanal başlangıç bakiyesi (₺)</span>
          <input type="number" min="1" step="1000" value={initialCash} onChange={event => setInitialCash(event.target.value)}/>
        </label>
        <label className="field"><span className="field-label">Başlangıç tarihi</span>
          <input type="date" value={start} max={end} onChange={event => setStart(event.target.value)}/>
        </label>
        <label className="field"><span className="field-label">Bitiş tarihi</span>
          <input type="date" value={end} min={start} onChange={event => setEnd(event.target.value)}/>
        </label>
        <label className="paper-checkbox"><input type="checkbox" checked={withFactors} onChange={event => setWithFactors(event.target.checked)}/>
          <span>Model sinyalinde piyasa göstergelerini kullan</span>
        </label>
        <Button icon="play" onClick={() => void run()} disabled={loading || running || !selectedStock || !matchingStocks.some(stock => stock.symbol === symbol) || !initialCash || !start || !end}>
          {running ? 'Karşılaştırma hesaplanıyor…' : 'Simülasyonu çalıştır'}
        </Button>
      </div>
      <p className="paper-form-note">Model karşılaştırması aynı kronolojik walk-forward katlarında yapılır. Hisse alımı tam adet sanal lotla, %0,10 komisyon ve %0,05 fiyat kaymasıyla hesaplanır. AL/TUT/SAT sinyali portföyde otomatik işlem yapmaz.</p>
    </Card>

    {loading && <Card><p className="empty-state">BIST 30 kataloğu yükleniyor…</p></Card>}
    {error && <Notice error message={error}/>}
    {notice && !error && <Notice message={notice}/>}

    {selectedStock && <StockDevelopments symbol={selectedStock.symbol}/>}

    {active && <>
      <div className="paper-status-row">
        <div><span>Son fiyat</span><b>{money(active.quote.price)}</b><small>{active.quote.source} · {timestamp(active.quote.as_of)} · gecikmeli olabilir</small></div>
        <div><span>Son günlük CSV</span><b>{dateLabel(active.data_as_of)}</b><small>{active.symbol}</small></div>
        <div><span>Sonraki seans sinyali</span><b><Pill tone={signalTone(action!)}>{signalLabels[action!]}</Pill></b><small>{dateLabel(active.signal.target_session)} için · {dateLabel(active.signal.date)} verisi</small></div>
        {active.quote.stale && <div className="paper-stale"><Pill tone="yellow">Gecikmeli / eski</Pill><small>{active.quote.message}</small></div>}
      </div>

      <div className="metrics-grid">
        <StatCard label="Backtest getirisi" value={percent(active.backtest.metrics.total_return)} note={`${dateLabel(active.start)} – ${dateLabel(active.end)}`} icon="trend" tone="green"/>
        <StatCard label="Sanal portföy değeri" value={money(active.portfolio.total_value)} note={`${active.portfolio.shares} tam adet · ${money(active.portfolio.cash)} nakit`} icon="chart" tone="cyan"/>
        <StatCard label="Portföy kâr / zarar" value={money(active.portfolio.profit_loss)} note={percent(active.portfolio.return_pct)} icon="activity" tone={active.portfolio.profit_loss >= 0 ? 'green' : 'yellow'}/>
        <StatCard label="Walk-forward doğruluğu" value={percent(active.classification_metrics.accuracy)} note={`Baseline ${percent(active.classification_metrics.majority_accuracy)} · ${active.classification_metrics.samples} etiket`} icon="target" tone="purple"/>
      </div>

      <Card>
        <CardHead title="Sanal pozisyon" sub={`Alım verisi ${timestamp(active.portfolio.entry_as_of)}`}/>
        <div className="paper-events-grid">
          <div><span>Başlangıç bakiyesi</span><b>{money(active.portfolio.initial_cash)}</b></div>
          <div><span>Sanal alım fiyatı</span><b>{money(active.portfolio.entry_price)}</b></div>
          <div><span>Güncel pozisyon değeri</span><b>{money(active.portfolio.position_value)}</b></div>
          <div><span>Alım maliyeti</span><b>{money(active.portfolio.entry_commission_and_slippage)}</b></div>
        </div>
      </Card>

      <div className="paper-results-grid">
        <Card>
          <CardHead title="Backtest sermaye eğrisi" sub={`${active.model_name} · ${active.with_market_factors ? 'Piyasa göstergeleri dahil' : 'Yalnızca hisse özellikleri'}`}/>
          <EquityCurve points={active.backtest.daily}/>
          <div className="paper-chart-summary"><span>Sharpe <b>{number(active.backtest.metrics.sharpe_ratio, 2)}</b></span>
            <span>En büyük düşüş <b>{percent(active.backtest.metrics.max_drawdown)}</b></span>
            <span>Kapanan pozisyon <b>{number(active.backtest.metrics.closed_trade_count, 0)}</b></span>
            <span>Toplam maliyet <b>{money(active.backtest.metrics.total_cost)}</b></span></div>
        </Card>
        <Card className="paper-signal-card">
          <CardHead title="AL / TUT / SAT olasılıkları" sub={`Bir sonraki seans: ${dateLabel(active.signal.target_session)}`}/>
          <div className="paper-signal-action" data-tone={signalTone(action!)}>{signalLabels[action!]}</div>
          <div className="class-probabilities">{(['buy', 'hold', 'sell'] as const).map((key, index) => {
            const value = [active.signal.prob_buy, active.signal.prob_hold, active.signal.prob_sell][index]
            return <div key={key}><span><b>{signalLabels[key]}</b><small>{percent(value)}</small></span>
              <i><span style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%` }}/></i></div>
          })}</div>
          <div className="paper-signal-meta">Model: {active.model_name}<br/>Tahmin verisi: {active.signal.as_of ? timestamp(active.signal.as_of) : dateLabel(active.signal.date)}<br/>
            {active.signal.stale ? 'Eski veri' : active.signal.provisional ? 'Geçici sinyal' : 'Kapanış sinyali'}<br/>
            En sık sınıf doğruluğu: {percent(active.signal.majority_accuracy)}
            {active.signal.warning && <><br/><span className="paper-calendar-note">{active.signal.warning}</span></>}
            {active.signal.calendar_note && <><br/><span className="paper-calendar-note">{active.signal.calendar_note}</span></>}</div>
        </Card>
      </div>

      <Card>
        <CardHead title="Model ve piyasa göstergesi karşılaştırması"
          sub="Aynı değerlendirme katlarında, her model için faktörlü ve faktörsüz sonuçlar."/>
        <div className="table-wrap"><table><thead><tr><th>Model</th><th>Özellikler</th><th>Doğruluk</th><th>Baseline</th><th>Makro F1</th><th>Backtest getirisi</th><th>Sharpe</th><th>Max düşüş</th></tr></thead>
          <tbody>{active.comparison.map(row => <tr key={`${row.model}:${row.market_factors}`}>
            <td>{row.model_name}</td><td>{row.market_factors ? 'Piyasa göstergeleri' : 'Hisse özellikleri'}</td>
            <td>{percent(row.accuracy)}</td><td>{percent(row.majority_accuracy)}</td><td>{number(row.macro_f1, 3)}</td>
            <td>{percent(row.total_return)}</td><td>{number(row.sharpe_ratio, 2)}</td><td>{percent(row.max_drawdown)}</td>
          </tr>)}</tbody></table></div>
      </Card>

      <Card>
        <CardHead title="Güncel piyasa göstergeleri" sub="Son Yahoo günlük kapanışı; piyasa göstergeleri model karşılaştırmasında bir seans gecikmeyle kullanılır."/>
        <div className="paper-events-grid">{active.market_events.map(event => <div key={event.key}>
          <span>{event.name}</span><b>{number(event.last_close, 3)}</b>
          <small>Son değişim {percent(event.change)} · {event.symbol} · {dateLabel(event.as_of)}{event.stale ? ' · eski veri' : ''}</small>
        </div>)}</div>
      </Card>
    </>}

    <Card>
      <CardHead title="Kaydedilmiş simülasyonlar" sub="Bu hesaba ait simülasyonlar."/>
      {history.length ? <div className="table-wrap"><table><thead><tr><th>Hisse</th><th>Model</th><th>Dönem</th><th>Backtest getirisi</th><th>Oluşturulma</th><th/></tr></thead>
        <tbody>{history.map(item => <tr key={item.id}><td>{item.name} · {ticker(item.symbol)}</td><td>{item.model_name}</td>
          <td>{dateLabel(item.start)} – {dateLabel(item.end)}</td><td>{percent(item.backtest.metrics.total_return)}</td>
          <td>{dateLabel(item.created_at)}</td><td><Button variant="secondary" onClick={() => void openSaved(item.id)}>Aç</Button></td></tr>)}</tbody></table></div>
        : <p className="empty-state">Henüz kaydedilmiş simülasyon yok.</p>}
    </Card>
  </div>
}
