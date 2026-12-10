import { useEffect, useState, type FormEvent } from 'react'
import { api, ApiError, errorText } from './api'
import { paperPost } from './paperSession'
import { PaperPortfolio } from './PaperPortfolio'
import { Button, Card, CardHead, Notice } from './ui'

type User = { id: number; email: string }

export function PaperAccount() {
  const [user, setUser] = useState<User | null>(null)
  const [ready, setReady] = useState(false)
  const [register, setRegister] = useState(false)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    const controller = new AbortController()
    api<User>('/auth/me', { signal: controller.signal }).then(value => { if (!controller.signal.aborted) setUser(value) }).catch(failure => {
      if (!controller.signal.aborted && !(failure instanceof ApiError && failure.status === 401)) {
        setError(errorText(failure))
      }
    }).finally(() => { if (!controller.signal.aborted) setReady(true) })
    return () => controller.abort()
  }, [])

  const authenticate = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault()
    setBusy(true)
    setError('')
    try {
      setUser(await paperPost<User>(register ? '/auth/register' : '/auth/login', { email, password }))
      setPassword('')
    } catch (failure) { setError(errorText(failure)) }
    finally { setBusy(false) }
  }

  const logout = async () => {
    setBusy(true)
    setError('')
    try {
      await paperPost('/auth/logout')
      setUser(null)
    } catch (failure) { setError(errorText(failure)) }
    finally { setBusy(false) }
  }

  if (!ready) return <Card><p className="empty-state" role="status">Oturum kontrol ediliyor…</p></Card>
  if (user) return <div className="screen-stack">
    <Card className="paper-account-bar">
      <span>{user.email}</span>
      <Button variant="secondary" disabled={busy} onClick={() => void logout()}>Çıkış yap</Button>
    </Card>
    {error && <Notice error message={error}/>}
    <PaperPortfolio key={user.id} onSessionExpired={() => {
      setUser(null)
      setError('Oturum süresi doldu. Yeniden giriş yapın.')
    }}/>
  </div>

  return <Card className="paper-auth">
    <CardHead title={register ? 'Hesap oluştur' : 'Sanal portföye giriş yap'}
      sub="Simülasyonların bu bilgisayardaki hesabında saklanır."/>
    {error && <Notice error message={error}/>}
    <form className="paper-auth-form" onSubmit={event => void authenticate(event)}>
      <label className="field"><span className="field-label">E-posta adresi</span>
        <input autoComplete="email" type="email" maxLength={254} required
          value={email} onChange={event => setEmail(event.target.value)}/>
      </label>
      <label className="field"><span className="field-label">Parola</span>
        <input type="password" autoComplete={register ? 'new-password' : 'current-password'}
          minLength={8} maxLength={128} required value={password} onChange={event => setPassword(event.target.value)}/>
      </label>
      <div className="paper-auth-actions">
        <button className="btn btn-primary" type="submit" disabled={busy}>
          {busy ? 'İşleniyor…' : register ? 'Kayıt ol' : 'Giriş yap'}
        </button>
        <button className="btn btn-secondary" type="button" disabled={busy} onClick={() => {
          setRegister(!register); setError(''); setPassword('')
        }}>{register ? 'Giriş ekranına dön' : 'Hesap oluştur'}</button>
      </div>
    </form>
  </Card>
}
