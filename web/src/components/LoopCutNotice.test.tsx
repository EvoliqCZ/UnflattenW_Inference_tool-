import { render, screen } from '@testing-library/react'
import { beforeEach, describe, expect, it } from 'vitest'
import i18n from '@/i18n'
import type { components } from '@/api/schema'
import { LoopCutNotice } from './LoopCutNotice'

type DiagnosticOutcome = components['schemas']['DiagnosticOutcome']

function buildOutcome(overrides: Partial<DiagnosticOutcome> = {}): DiagnosticOutcome {
  return {
    canonical_ast_produced: true,
    claim_scope: 'diagnostic',
    docx_chain: null,
    docx_produced: true,
    prediction_ir_status: 'sealed',
    reason_codes: [],
    ...overrides,
  }
}

describe('LoopCutNotice', () => {
  beforeEach(async () => {
    await i18n.changeLanguage('sk')
  })

  it('should render nothing when reason_codes does not carry DOCX_PAGE_CUT_AT_LOOP', () => {
    const { container } = render(<LoopCutNotice outcome={buildOutcome({ reason_codes: ['DOCX_FONT_SUBSTITUTED'] })} />)

    expect(container).toBeEmptyDOMElement()
  })

  it('should render the notice (with icon) when reason_codes carries DOCX_PAGE_CUT_AT_LOOP', () => {
    render(<LoopCutNotice outcome={buildOutcome({ reason_codes: ['DOCX_PAGE_CUT_AT_LOOP'] })} />)

    expect(screen.getByText(/strana je neúplná/)).toBeInTheDocument()
    expect(document.querySelector('svg[aria-hidden="true"]')).toBeInTheDocument()
  })

  it('should never render a close button', () => {
    render(<LoopCutNotice outcome={buildOutcome({ reason_codes: ['DOCX_PAGE_CUT_AT_LOOP'] })} />)

    expect(screen.queryByRole('button')).not.toBeInTheDocument()
  })
})
