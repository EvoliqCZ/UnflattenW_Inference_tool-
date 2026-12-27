import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { HttpResponse, http } from 'msw'
import { beforeEach, describe, expect, it } from 'vitest'
import type { Problem } from '@/api/problem'
import i18n from '@/i18n'
import { server } from '@/test/msw/server'
import { settingsResponse } from '@/test/msw/fixtures'
import type { SettingsResponse } from './api'
import { SpeculatorSelect } from './SpeculatorSelect'

type Speculator = NonNullable<SettingsResponse['speculator']>

const moe: Speculator = { value: 'ngram', default: 'ngram', locked: false, choices: ['off', 'ngram', 'ngram+dflash2'] }

function serveSettings(speculator: () => Speculator | null) {
  let reads = 0
  server.use(
    http.get('/v1/settings', () => {
      reads += 1
      return HttpResponse.json({ ...settingsResponse, speculator: speculator() })
    }),
  )
  return () => reads
}

function renderSelect() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })
  return render(
    <QueryClientProvider client={client}>
      <SpeculatorSelect />
    </QueryClientProvider>,
  )
}

function problemResponse(status: number) {
  const problem: Problem = {
    blockers: null,
    code: 'REQUEST_INVALID',
    max_pages: null,
    retry_after_seconds: null,
    retryable: false,
    status,
    title: 'Request invalid',
    type: null,
  }
  return HttpResponse.json(problem, { status, headers: { 'Content-Type': 'application/problem+json' } })
}

/** Answers every save by storing what was sent; `bodies` collects the request bodies. */
function serveSaves(initial: Speculator) {
  let stored = initial
  const bodies: unknown[] = []
  serveSettings(() => stored)
  server.use(
    http.put('/v1/settings/speculator', async ({ request }) => {
      const body = (await request.json()) as { value: Speculator['value'] | null }
      bodies.push(body)
      stored = { ...stored, value: body.value ?? stored.default }
      return HttpResponse.json({ ...settingsResponse, speculator: stored })
    }),
  )
  return bodies
}

async function pick(select: HTMLElement, name: string) {
  await userEvent.click(select)
  await userEvent.click(screen.getByRole('option', { name }))
}

function deferred() {
  let resolve!: () => void
  const promise = new Promise<void>((done) => {
    resolve = done
  })
  return { promise, resolve }
}

function findSelect() {
  return screen.findByRole('combobox', { name: 'Zrýchlenie čítania (Unflatten W MoE)' })
}

describe('SpeculatorSelect', () => {
  beforeEach(async () => {
    await i18n.changeLanguage('sk')
  })

  it('hides the select for a dense model', async () => {
    const reads = serveSettings(() => null)
    const { container } = renderSelect()

    await waitFor(() => {
      expect(reads()).toBe(1)
    })
    // The answer has to reach the component before "nothing is shown" means anything.
    await new Promise((resolve) => setTimeout(resolve, 50))

    expect(container).toBeEmptyDOMElement()
  })

  it('saves the choice and shows the stored value', async () => {
    let stored = moe
    let sentBody: unknown = null
    serveSettings(() => stored)
    server.use(
      http.put('/v1/settings/speculator', async ({ request }) => {
        sentBody = await request.json()
        stored = { ...moe, value: 'off' }
        return HttpResponse.json({ ...settingsResponse, speculator: stored })
      }),
    )
    renderSelect()
    const select = await findSelect()
    expect(select).toHaveTextContent('N-gram')
    expect(
      screen.getByText(
        'Zrýchlenie ovplyvňuje, ako rýchlo sa prečíta strana; zmenená voľba platí od ďalšieho dokumentu.',
      ),
    ).toBeInTheDocument()

    await userEvent.click(select)
    await userEvent.click(screen.getByRole('option', { name: 'Bez zrýchlenia' }))

    await waitFor(() => {
      expect(select).toHaveTextContent('Bez zrýchlenia')
    })
    expect(sentBody).toEqual({ value: 'off' })
  })

  it.each([409, 422])('returns the select after a failed save (%i)', async (status) => {
    let stored: Speculator = { ...moe, value: 'off' }
    const reads = serveSettings(() => stored)
    server.use(
      http.put('/v1/settings/speculator', () => {
        // Another tab saved in the meantime: the second read differs from the first and from the pick.
        stored = { ...moe, value: 'ngram' }
        return problemResponse(status)
      }),
    )
    renderSelect()
    const select = await findSelect()
    expect(select).toHaveTextContent(/^Bez zrýchlenia$/)

    await pick(select, 'N-gram a DFlash 2')

    expect(await screen.findByRole('alert')).toHaveTextContent('Neplatná požiadavka')
    await waitFor(() => {
      expect(select).toHaveTextContent(/^N-gram$/)
    })
    expect(reads()).toBe(2)
  })

  it('picking the default stores no choice', async () => {
    const bodies = serveSaves({ ...moe, value: 'off' })
    renderSelect()
    const select = await findSelect()

    await pick(select, 'N-gram')

    await waitFor(() => {
      expect(select).toHaveTextContent(/^N-gram$/)
    })
    expect(bodies).toEqual([{ value: null }])
  })

  it('saves DFlash 2 when it is offered', async () => {
    const bodies = serveSaves(moe)
    renderSelect()
    const select = await findSelect()

    await pick(select, 'N-gram a DFlash 2')

    await waitFor(() => {
      expect(select).toHaveTextContent(/^N-gram a DFlash 2$/)
    })
    expect(bodies).toEqual([{ value: 'ngram+dflash2' }])
  })

  it('drops the message after a later successful save', async () => {
    serveSaves(moe)
    server.use(http.put('/v1/settings/speculator', () => problemResponse(422), { once: true }))
    renderSelect()
    const select = await findSelect()
    await pick(select, 'Bez zrýchlenia')
    expect(await screen.findByRole('alert')).toBeInTheDocument()

    await pick(select, 'Bez zrýchlenia')

    await waitFor(() => {
      expect(select).toHaveTextContent(/^Bez zrýchlenia$/)
    })
    expect(screen.queryByRole('alert')).not.toBeInTheDocument()
  })

  it('starts the second save only after the first has ended', async () => {
    const log: string[] = []
    const { promise: firstHeld, resolve: releaseFirst } = deferred()
    serveSettings(() => moe)
    server.use(
      http.put('/v1/settings/speculator', async ({ request }) => {
        const { value } = (await request.json()) as { value: string }
        log.push(`start ${value}`)
        if (value === 'off') {
          await firstHeld
        }
        log.push(`end ${value}`)
        return HttpResponse.json({ ...settingsResponse, speculator: moe })
      }),
    )
    renderSelect()
    const select = await findSelect()

    await pick(select, 'Bez zrýchlenia')
    await waitFor(() => {
      expect(log).toEqual(['start off'])
    })
    await pick(select, 'N-gram a DFlash 2')
    // Long enough for a second request that does not wait to reach the handler.
    await new Promise((resolve) => setTimeout(resolve, 50))
    expect(log).toEqual(['start off'])

    releaseFirst()

    await waitFor(() => {
      expect(log).toEqual(['start off', 'end off', 'start ngram+dflash2', 'end ngram+dflash2'])
    })
  })

  it('says the service did not answer when the save cannot reach it', async () => {
    serveSettings(() => moe)
    server.use(http.put('/v1/settings/speculator', () => HttpResponse.error()))
    renderSelect()
    const select = await findSelect()

    await userEvent.click(select)
    await userEvent.click(screen.getByRole('option', { name: 'Bez zrýchlenia' }))

    expect(await screen.findByRole('alert')).toHaveTextContent(i18n.t('login.networkError'))
    expect(select).toHaveTextContent('N-gram')
  })

  it('shows DFlash 2 as not available yet', async () => {
    serveSettings(() => ({ ...moe, choices: ['off', 'ngram'] }))
    renderSelect()

    await userEvent.click(await findSelect())

    expect(screen.getAllByRole('option')).toHaveLength(3)
    expect(screen.getByRole('option', { name: 'N-gram a DFlash 2 – zatiaľ nedostupné' })).toHaveAttribute(
      'aria-disabled',
      'true',
    )
    expect(screen.getByRole('option', { name: 'N-gram' })).not.toHaveAttribute('aria-disabled', 'true')
  })

  it('shows a locked select with its reason', async () => {
    serveSettings(() => ({ ...moe, value: 'off', default: 'off', locked: true }))
    renderSelect()

    const select = await findSelect()

    expect(select).toBeDisabled()
    expect(select).toHaveTextContent('Bez zrýchlenia')
    expect(screen.getByText('Túto voľbu nastavil prevádzkovateľ služby, tu sa nedá zmeniť.')).toBeInTheDocument()
  })
})
