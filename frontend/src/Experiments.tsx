import { useState } from 'react'
import { number, percent, useResource } from './api'
import { Button, Card, CardHead, Notice, Pill, ResearchBanner } from './ui'

type SummaryRow = {
  target: string; fmt: string; n: string; start_mean: string; final_mean: string
  gain_mean: string; gain_std: string; rounds_mean: string; tokens_mean: string
}
type ExperimentRow = Record<string, string>
type GARow = Record<string, string>
type SavedResults = { summary: SummaryRow[]; experiments: ExperimentRow[]; ga: GARow[] }

const formatLabels: Record<string, string> = {
  none: 'Geri bildirim yok', score: 'Yalnızca skor', line: 'Satır ve operatör', full: 'Tam mutant kodu',
}
const asNumber = (value?: string) => value === undefined || value === '' ? null : Number(value)
const formatName = (value: string) => formatLabels[value] ?? value

function SavedTables({ data }: { data: SavedResults }) {
  return <>
    <Card>
      <CardHead title="Özet sonuçlar" sub={`${data.summary.length} hedef ve geri bildirim grubu`} />
      {data.summary.length ? <div className="table-wrap"><table><thead><tr>
        <th>Hedef</th><th>Geri bildirim</th><th>Koşu</th><th>Başlangıç skoru</th><th>Son skor</th>
        <th>Ortalama artış</th><th>Tur</th><th>Token</th>
      </tr></thead><tbody>{data.summary.map((row, i) => <tr key={`${row.target}-${row.fmt}-${i}`}>
        <td><code>{row.target}</code></td><td>{formatName(row.fmt)}</td><td>{number(asNumber(row.n), 0)}</td>
        <td>{percent(asNumber(row.start_mean))}</td><td>{percent(asNumber(row.final_mean))}</td>
        <td>{percent(asNumber(row.gain_mean))}</td><td>{number(asNumber(row.rounds_mean), 1)}</td>
        <td>{number(asNumber(row.tokens_mean), 0)}</td>
      </tr>)}</tbody></table></div> : <p className="empty-state">Henüz özet sonuç dosyası yok.</p>}
    </Card>
    <Card>
      <CardHead title="Kayıtlı deney adımları" sub={`${data.experiments.length} satır · results/experiments.csv`} />
      {data.experiments.length ? <div className="table-wrap"><table><thead><tr>
        <th>Tarih</th><th>Hedef</th><th>Model</th><th>Geri bildirim</th><th>Tur</th><th>Test</th>
        <th>Mutasyon skoru</th><th>Token</th><th>Süre</th>
      </tr></thead><tbody>{data.experiments.map((row, i) => <tr key={`${row.run_id}-${row.round}-${i}`}>
        <td>{row.started_at?.replace('T', ' ').replace('+00:00', ' UTC')}</td><td><code>{row.target}</code></td>
        <td>{row.model}</td><td>{formatName(row.fmt)}</td><td>{row.round}</td>
        <td>{row.tests_valid}/{row.tests_generated}</td><td>{percent(asNumber(row.score))}</td>
        <td>{number((asNumber(row.prompt_tokens) ?? 0) + (asNumber(row.completion_tokens) ?? 0), 0)}</td>
        <td>{number(asNumber(row.llm_seconds), 1)} sn</td>
      </tr>)}</tbody></table></div> : <p className="empty-state">Henüz deney satırı yok.</p>}
    </Card>
    <Card>
      <CardHead title="Genetik algoritma" sub={`${data.ga.length} satır · results/ga.csv`} />
      {data.ga.length ? <div className="table-wrap"><table><thead><tr>
        <th>Tarih</th><th>Hedef modül</th><th>GA skoru</th><th>LLM skoru</th><th>LLM + GA</th>
        <th>Üretilen test</th><th>Süre</th><th>Durum</th>
      </tr></thead><tbody>{data.ga.map((row, i) => <tr key={`${row.started_at}-${row.target}-${i}`}
        className={row.error ? 'ga-error-row' : undefined}>
        <td>{row.started_at?.replace('T', ' ').replace('+00:00', ' UTC')}</td>
        <td><code>{row.target}</code></td><td>{percent(asNumber(row.ga_score_inprocess))}</td>
        <td>{percent(asNumber(row.llm_score))}</td><td>{percent(asNumber(row.llm_ga_score))}</td>
        <td>{number(asNumber(row.ga_tests), 0)}</td><td>{number(asNumber(row.ga_seconds), 1)} sn</td>
        <td>{row.error ? <span title={row.error}><Pill tone="red">Hata</Pill></span>
          : <Pill tone="green">Tamamlandı</Pill>}</td>
      </tr>)}</tbody></table></div>
        : <p className="empty-state">GA sonuçları henüz eklenmedi.</p>}
    </Card>
  </>
}

export function TestCenter() {
  const [version, setVersion] = useState(0)
  const result = useResource<SavedResults>('/research/results', version)
  return <div className="screen-stack">
    <style>{`.ga-error-row { background: #7f1d1d22; }`}</style>
    <ResearchBanner />
    <Card><CardHead title="Kayıtlı deneyler" sub="Yusuf’un kaydedilmiş sonuçları · salt okunur"
      action={<Pill tone="cyan">Yalnızca görüntüleme</Pill>} />
      <div className="config-summary"><span>Bu ekranda sunucuda LLM veya mutmut çalıştırılmaz.</span>
        <Button variant="secondary" icon="refresh" onClick={() => setVersion(value => value + 1)}>Yenile</Button>
      </div>
    </Card>
    {result.error && <Notice error message={result.error} />}
    {result.data && <SavedTables data={result.data} />}
    {result.loading && <Card><p className="empty-state">Kayıtlı sonuçlar yükleniyor…</p></Card>}
  </div>
}

export function ComparisonScreen() {
  const result = useResource<SavedResults>('/research/results')
  const rows = result.data?.summary ?? []
  return <div className="screen-stack">
    <ResearchBanner />
    {result.error && <Notice error message={result.error} />}
    <Card><CardHead title="Model ve geri bildirim karşılaştırmaları"
      sub="Kayıtlı results/summary.csv verileri" action={<Pill tone="cyan">Salt okunur</Pill>} />
      {rows.length ? <div className="actual-bars">{rows.map((row, i) => <div key={`${row.target}-${row.fmt}-${i}`}>
        <span>{row.target} · {formatName(row.fmt)} · {row.n} koşu</span>
        <div><i className={`method-${row.fmt}`} style={{ width: `${Math.max(0, Math.min(100, (asNumber(row.final_mean) ?? 0) * 100))}%` }} /></div>
        <b>{percent(asNumber(row.final_mean))}</b>
      </div>)}</div> : <p className="empty-state">{result.loading ? 'Sonuçlar yükleniyor…' : 'Kayıtlı karşılaştırma yok.'}</p>}
    </Card>
  </div>
}
