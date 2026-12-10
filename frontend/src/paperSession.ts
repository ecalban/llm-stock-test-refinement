import { api } from './api'

export async function paperPost<T>(path: string, data?: unknown): Promise<T> {
  const { csrf_token } = await api<{ csrf_token: string }>('/auth/csrf')
  return api<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-CSRF-Token': csrf_token },
    body: data === undefined ? undefined : JSON.stringify(data),
  })
}
