import { useEffect, useState, type FormEvent } from 'react'
import { api, ApiError, errorText } from './api'
import { paperPost } from './paperSession'
import { PaperPortfolio } from './PaperPortfolio'
import { Button, Card, Notice } from './ui'

type User = { id: number; email: string }

export function PaperAccount() {
  const [user, setUser] = useState<User | null>(null)
  const [ready, setReady] = useState(false)
  const [register, setRegister] = useState(false)
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [showPassword, setShowPassword] = useState(false)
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
    if (busy) return
    setBusy(true)
    setError('')
    try {
      setUser(await paperPost<User>(register ? '/auth/register' : '/auth/login', { email, password }))
      setPassword('')
      setShowPassword(false)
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

  const changeMode = (createAccount: boolean) => {
    if (busy || register === createAccount) return
    setRegister(createAccount)
    setError('')
    setPassword('')
    setShowPassword(false)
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

  return <div className="paper-auth-shell">
    <section className="paper-auth" aria-labelledby="paper-auth-title">
      <div className="paper-auth-intro">
        <p className="paper-auth-kicker">BIST AI LAB</p>
        <p className="paper-auth-lead">Yatırım senaryolarını karşılaştır.</p>
        <p className="paper-auth-description">BIST 30 hisselerini incele. Farklı modellerin geçmiş performansını kendi sanal bakiyenle dene.</p>
        <div className="paper-auth-meta">
          <span>3 tahmin modeli</span>
          <span>Kayıtlı simülasyonlar</span>
        </div>
      </div>

      <div className="paper-auth-panel">
        <div className="paper-auth-modes" role="group" aria-label="Hesap işlemi">
          <button type="button" aria-pressed={!register} disabled={busy} onClick={() => changeMode(false)}>Giriş yap</button>
          <button type="button" aria-pressed={register} disabled={busy} onClick={() => changeMode(true)}>Hesap oluştur</button>
        </div>
        <div className="paper-auth-copy">
          <h2 id="paper-auth-title">{register ? 'Hesabını oluştur' : 'Portföyüne giriş yap'}</h2>
          <p>{register
            ? 'Sanal portföylerini ve simülasyonlarını bu bilgisayardaki hesabında sakla.'
            : 'Kayıtlı simülasyonlarına ulaşmak için hesabına giriş yap.'}</p>
        </div>
        {error && <Notice error message={error}/>}
        <form className="paper-auth-form" aria-busy={busy} onSubmit={event => void authenticate(event)}>
          <div className="paper-auth-field">
            <label htmlFor="paper-email">E-posta adresi</label>
            <input id="paper-email" name="email" autoComplete="email" type="email" maxLength={254} required
              placeholder="ornek@eposta.com" value={email} onChange={event => setEmail(event.target.value)}/>
          </div>
          <div className="paper-auth-field">
            <label htmlFor="paper-password">Parola</label>
            <div className="paper-auth-password">
              <input id="paper-password" name="password" type={showPassword ? 'text' : 'password'}
                autoComplete={register ? 'new-password' : 'current-password'}
                minLength={8} maxLength={128} required
                aria-describedby={register ? 'paper-password-hint' : undefined}
                value={password} onChange={event => setPassword(event.target.value)}/>
              <button type="button" aria-label={showPassword ? 'Parolayı gizle' : 'Parolayı göster'}
                onClick={() => setShowPassword(value => !value)}>{showPassword ? 'Gizle' : 'Göster'}</button>
            </div>
            {register && <small id="paper-password-hint">8 ile 128 karakter arasında bir parola kullan.</small>}
          </div>
          <button className="btn btn-primary paper-auth-submit" type="submit" disabled={busy}>
            {busy ? (register ? 'Hesap oluşturuluyor…' : 'Giriş yapılıyor…') : register ? 'Hesap oluştur' : 'Giriş yap'}
          </button>
        </form>
      </div>
    </section>
  </div>
}
