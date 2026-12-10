import { useState } from 'react'
import { dateLabel, ticker, useResource } from './api'
import { Card, CardHead, Notice, Pill, Select } from './ui'

type Development = {
  published_at: string; kind: 'KAP' | 'Haber'; title: string
  source: string; url: string; fact: string; scenario: string
}
type Developments = { state: 'ok' | 'missing' | 'unavailable'; items: Development[] }

export function StockDevelopments({ symbol }: { symbol: string }) {
  const [days, setDays] = useState('14')
  const result = useResource<Developments>(`/paper/stocks/${encodeURIComponent(symbol)}/developments?days=${days}`)
  return <Card className="stock-developments">
    <CardHead title={`Son ${days} gün · ${ticker(symbol)}`}
      sub="Kaynaklı KAP ve haber kayıtları. Olası etkiler yorumdur ve modelin AL/TUT/SAT sinyalini değiştirmez."/>
    <Select label="Gelişme dönemi" value={days} onChange={setDays}>
      {[7, 14, 30].map(value => <option key={value} value={value}>{value} gün</option>)}
    </Select>
    {result.loading && <p className="empty-state" role="status">Gelişmeler yükleniyor…</p>}
    {(result.error || result.data?.state === 'unavailable') &&
      <Notice error message="Gelişme kayıtları şu anda okunamadı."/>}
    {result.data?.state === 'missing' && <p className="empty-state">Yerel haber ve KAP kaynağı henüz hazırlanmadı.</p>}
    {result.data?.state === 'ok' && !result.data.items.length &&
      <p className="empty-state">Bu hisse için seçilen döneme ait kayıt bulunamadı.</p>}
    {!!result.data?.items.length && <ul className="development-list">{result.data.items.map(item =>
      <li key={item.url}>
        <div><Pill tone="cyan">{item.kind}</Pill> <small>{dateLabel(item.published_at)} · {item.source}</small></div>
        <h3>{item.title}</h3>
        <p>{item.fact}</p>
        <p><strong>Olası etki</strong> {item.scenario}</p>
        <a href={item.url} target="_blank" rel="noopener noreferrer">Kaynağı aç</a>
      </li>
    )}</ul>}
  </Card>
}
