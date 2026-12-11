import { useEffect, useMemo, useState } from 'react'
import { api, errorText, money, percent, signalLabels, signalTone, ticker, type Signal } from './api'
import { Button, Card, CardHead, Notice, Pill } from './ui'

interface ReplayRecord {
  time: string
  symbol: string
  price: number | null
  prob_buy: number | null
  prob_hold: number | null
  prob_sell: number | null
  action: Signal
  provisional: boolean
  stale?: boolean
}

interface ReplayResponse {
  date: string
  records: ReplayRecord[]
  unavailable_symbols: string[]
}

const SYMBOLS = ['THYAO.IS', 'ASELS.IS', 'TUPRS.IS', 'BIMAS.IS', 'AKBNK.IS']
const clock = (value?: string | null) => value ? new Intl.DateTimeFormat('tr-TR', {
  hour: '2-digit', minute: '2-digit', timeZone: 'Europe/Istanbul',
}).format(new Date(value)) : '—'
const displayDay = (value: string) => value ? value.split('-').reverse().join('.') : '—'

export function LiveReplay({ onExit }: { onExit: () => void }) {
  const [days, setDays] = useState<string[]>([])
  const [day, setDay] = useState('')
  const [records, setRecords] = useState<ReplayRecord[]>([])
  const [index, setIndex] = useState(0)
  const [speed, setSpeed] = useState(5)
  const [playing, setPlaying] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [unavailable, setUnavailable] = useState<string[]>([])

  useEffect(() => {
    let active = true
    api<string[]>('/live/replay/days').then(values => {
      if (!active) return
      setDays(values)
      setDay(values[0] ?? '')
    }).catch(reason => { if (active) setError(errorText(reason)) })
    return () => { active = false }
  }, [])

  const times = useMemo(() => [...new Set(records.map(row => row.time))].sort(), [records])

  useEffect(() => {
    if (!playing || times.length < 2) return
    if (index >= times.length - 1) {
      setPlaying(false)
      return
    }
    const interval = window.setInterval(() => {
      setIndex(current => Math.min(times.length - 1, current + speed))
    }, 1000)
    return () => window.clearInterval(interval)
  }, [index, playing, speed, times.length])

  const openReplay = async () => {
    if (!day) return
    setLoading(true)
    setError('')
    setPlaying(false)
    try {
      const result = await api<ReplayResponse>(`/live/replay?date=${encodeURIComponent(day)}`)
      setRecords(result.records)
      setUnavailable(result.unavailable_symbols ?? [])
      setIndex(0)
    } catch (reason) {
      setError(errorText(reason))
      setRecords([])
    } finally {
      setLoading(false)
    }
  }

  const currentTime = times[index]
  const currentRows = SYMBOLS.map(symbol => {
    const matching = records.filter(row => row.symbol === symbol && row.time <= (currentTime ?? ''))
    return matching[matching.length - 1] ?? {
      time: currentTime ?? '', symbol, price: null, prob_buy: null, prob_hold: null,
      prob_sell: null, action: 'hold' as Signal, provisional: false, stale: true,
    }
  })

  return <div className="screen-stack">
    <Card>
      <CardHead title={`Yeniden oynatma – ${displayDay(day)} seansı`}
        sub="Kaydedilmiş veya geçmiş dakika verilerinden hesaplanan sinyaller"
        action={<Pill tone="purple">Canlı veri değil</Pill>} />
      <div className="config-summary" style={{ flexWrap: 'wrap', gap: 10 }}>
        <label>Seans günü{' '}
          <input type="date" value={day} list="replay-days" onChange={event => setDay(event.target.value)} />
          <datalist id="replay-days">{days.map(value => <option key={value} value={value} />)}</datalist>
        </label>
        <Button variant="secondary" icon="history" onClick={() => void openReplay()} disabled={!day || loading}>
          {loading ? 'Seans yükleniyor…' : 'Seansı yükle'}
        </Button>
        <Button variant="secondary" icon="arrow" onClick={onExit}>Canlıya dön</Button>
      </div>
      {error && <Notice error message={error} />}
      {!days.length && !error && <p className="empty-state">Oynatılabilir seans henüz kaydedilmedi.</p>}
      {unavailable.length > 0 && <Notice message={`Bazı hisselerin dakika verisi alınamadı: ${unavailable.map(ticker).join(', ')}`} />}
    </Card>

    {records.length > 0 && <Card>
      <CardHead title="Dakika dakika sinyaller" sub={currentTime ? clock(currentTime) : '—'} />
      <div className="config-summary" style={{ flexWrap: 'wrap', gap: 10 }}>
        <Button variant="secondary" icon="play" onClick={() => {
          if (!playing && index >= times.length - 1) setIndex(0)
          setPlaying(value => !value)
        }}>{playing ? 'Durdur' : 'Devam et'}</Button>
        <label>Hız{' '}
          <select value={speed} onChange={event => setSpeed(Number(event.target.value))}>
            <option value={1}>1 sn = 1 dk</option>
            <option value={5}>1 sn = 5 dk</option>
            <option value={10}>1 sn = 10 dk</option>
          </select>
        </label>
        <input aria-label="Seans zaman çizgisi" type="range" min={0} max={Math.max(0, times.length - 1)}
          value={index} onChange={event => { setPlaying(false); setIndex(Number(event.target.value)) }} />
        <span>{times.length ? `${index + 1} / ${times.length}` : '0 / 0'}</span>
      </div>
      <div className="table-wrap"><table><thead><tr>
        <th>Hisse</th><th>Son fiyat</th><th>AL</th><th>TUT</th><th>SAT</th><th>Sinyal</th><th>Durum</th>
      </tr></thead><tbody>{currentRows.map((row, rowIndex) => <tr key={SYMBOLS[rowIndex]}>
        <td>{ticker(SYMBOLS[rowIndex])}</td>
        <td>{row?.price == null ? '—' : money(row.price)}</td>
        <td>{percent(row?.prob_buy)}</td><td>{percent(row?.prob_hold)}</td><td>{percent(row?.prob_sell)}</td>
        <td><Pill tone={signalTone(row.action)}>{signalLabels[row.action]}</Pill></td>
        <td>{row.stale ? <Pill tone="yellow">Yedek sinyal</Pill>
          : <Pill tone={row.provisional ? 'yellow' : 'green'}>{row.provisional ? 'Geçici' : 'Kesin'}</Pill>}</td>
      </tr>)}</tbody></table></div>
    </Card>}
  </div>
}
