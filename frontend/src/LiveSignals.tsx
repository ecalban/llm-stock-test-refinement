import { useEffect, useState } from 'react'
import { api, dateLabel, errorText, money, percent, signalLabels, signalTone, ticker, type Signal } from './api'
import { LiveReplay } from './LiveReplay'
import { Button, Card, CardHead, Icon, Notice, Pill } from './ui'

interface LiveSignal {
  symbol: string
  as_of?: string | null
  last_price?: number | null
  change_pct?: number | null
  action?: Signal
  prob_buy?: number | null
  prob_hold?: number | null
  prob_sell?: number | null
  provisional?: boolean
  model_accuracy?: number | null
  majority_accuracy?: number | null
  stale?: boolean
  message?: string | null
}

interface LiveStatus {
  market_open: boolean
  next_session_open: string
  last_final_close: string | null
  last_successful_refresh: string | null
}

const clock = (value?: string | null) => value ? new Intl.DateTimeFormat('tr-TR', {
  hour: '2-digit', minute: '2-digit', second: '2-digit', timeZone: 'Europe/Istanbul',
}).format(new Date(value)) : '—'
const dateTime = (value?: string | null) => value ? new Intl.DateTimeFormat('tr-TR', {
  dateStyle: 'short', hour: '2-digit', minute: '2-digit', timeZone: 'Europe/Istanbul',
}).format(new Date(value)) : '—'

export function LiveSignals() {
  const [rows, setRows] = useState<LiveSignal[]>([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [updated, setUpdated] = useState<string | null>(null)
  const [status, setStatus] = useState<LiveStatus | null>(null)
  const [replaying, setReplaying] = useState(false)

  useEffect(() => {
    let active = true
    const refresh = () => api<LiveSignal[]>('/live/signals').then(data => {
      if (!active) return
      setRows(data)
      setError('')
      setLoading(false)
      setUpdated(new Date().toISOString())
    }).catch(reason => {
      if (active) { setError(errorText(reason)); setLoading(false) }
    })
    const refreshStatus = () => api<LiveStatus>('/live/status').then(data => {
      if (active) setStatus(data)
    }).catch(() => {
      if (active) setStatus(null)
    })
    void refresh()
    void refreshStatus()
    const interval = window.setInterval(() => { void refresh(); void refreshStatus() }, 60_000)
    return () => { active = false; window.clearInterval(interval) }
  }, [])

  return <>
    <style>{`
      .live-table { min-width: 980px; }
      .live-table th, .live-table td { white-space: nowrap; }
      .live-table .prob { color: #b8c9dc; font-variant-numeric: tabular-nums; }
      .live-table .positive { color: #6ee7b7; }
      .live-table .negative { color: #fda4af; }
      .live-table .stock-name { color: #ecf4fd; font-weight: 700; }
      .live-table .stock-symbol { display: block; margin-top: 3px; color: #71839a; font: 10px ui-monospace, monospace; }
      .live-status-banner { margin: 12px 0; padding: 12px 16px; border: 1px solid #3b5364; border-radius: 12px; background: #102a38; color: #d8f3e8; font-weight: 700; }
      .live-stale-message { display: block; max-width: 230px; color: #aebed0; font-size: 10px; white-space: normal; }
      .live-disclaimer { position: fixed; z-index: 40; right: 0; bottom: 0; left: 244px; padding: 12px 18px; border-top: 1px solid #3b5364; background: #102a38f2; color: #c5e6ef; text-align: center; font-size: 11px; box-shadow: 0 -8px 24px #02061755; }
      .live-page { padding-bottom: 64px; }
      @media (max-width: 800px) { .live-disclaimer { left: 0; } }
    `}</style>
    {replaying ? <LiveReplay onExit={() => setReplaying(false)} /> : <div className="live-page">
      <Card>
        <CardHead title="Canlı piyasa sinyalleri" sub="Gün içi son fiyat ve üç sınıflı model olasılıkları"
          action={<div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
            <span className="header-date"><span>Son yenileme</span><b>{clock(updated)}</b></span>
            <Button variant="secondary" icon="history" onClick={() => setReplaying(true)}>Seansı yeniden oynat</Button>
          </div>}/>
        {error && <Notice error message={error}/>}
        <div className="live-status-banner" role="status">
          {status ? status.market_open
            ? `Seans açık – geçici sinyal, son güncelleme ${clock(status.last_successful_refresh)}`
            : `Piyasa kapalı – ${dateLabel(status.last_final_close)} kapanışına göre kesin sinyal, sonraki seans ${dateTime(status.next_session_open)}`
            : 'Piyasa durumu yükleniyor; mevcut sinyaller gösteriliyor.'}
        </div>
        <div className="table-wrap">
          <table className="live-table" aria-label="Canlı sinyaller">
            <thead><tr>
              <th>Hisse</th><th>Son fiyat</th><th>Değişim %</th><th>Öneri</th>
              <th>AL olasılığı</th><th>TUT olasılığı</th><th>SAT olasılığı</th>
              <th>Sinyal durumu</th><th>Saat (İstanbul)</th><th>Model doğruluğu / en sık sınıf</th>
            </tr></thead>
            <tbody>{rows.map(row => <tr key={row.symbol}>
              <td><span className="stock-name">{ticker(row.symbol)}</span><span className="stock-symbol">{row.symbol}</span></td>
              <>
                <td>{row.last_price == null ? '—' : money(row.last_price)}</td>
                <td className={(row.change_pct ?? 0) >= 0 ? 'positive' : 'negative'}>
                  {percent(row.change_pct)}
                </td>
                <td>{row.action ? <Pill tone={signalTone(row.action)}>{signalLabels[row.action]}</Pill> : '—'}</td>
                <td className="prob">{percent(row.prob_buy)}</td><td className="prob">{percent(row.prob_hold)}</td>
                <td className="prob">{percent(row.prob_sell)}</td>
                <td>{row.stale ? <><span title={row.message ?? undefined} aria-label={row.message ?? 'Eski sinyal'}><Pill tone="yellow">Eski sinyal</Pill></span>
                  {row.message && <small className="live-stale-message">{row.message}</small>}</>
                  : row.provisional == null ? '—' : <Pill tone={row.provisional ? 'yellow' : 'green'}>
                  {row.provisional ? 'Geçici' : 'Kesin'}
                </Pill>}</td>
                <td>{clock(row.as_of)}</td>
                <td>{percent(row.model_accuracy)} / {percent(row.majority_accuracy)}</td>
              </>
            </tr>)}
            {!rows.length && <tr><td colSpan={10} className="empty-state">
              {loading ? 'Canlı sinyaller yükleniyor…' : 'Henüz sinyal verisi yok.'}
            </td></tr>}</tbody>
          </table>
        </div>
        <div className="card-sub" style={{ marginTop: 12, display: 'flex', alignItems: 'center', gap: 6 }}>
          <Icon name="clock" size={13}/> Sayfa açıkken 60 saniyede bir yenilenir.
        </div>
      </Card>
    </div>}
    <aside className="live-disclaimer" role="note">
      Yatırım tavsiyesi değildir. Veriler gecikmeli olabilir; sinyal gün içinde geçicidir, kapanışta kesinleşir.
    </aside>
  </>
}
