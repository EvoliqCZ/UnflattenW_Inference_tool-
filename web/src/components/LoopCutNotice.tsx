import { AlertTriangle } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import type { components } from '@/api/schema'
import { Alert, AlertDescription } from '@/components/ui/alert'

type DiagnosticOutcome = components['schemas']['DiagnosticOutcome']

export interface LoopCutNoticeProps {
  outcome: DiagnosticOutcome
}

/**
 * A page of this job is incomplete (`loop-cut.v0`): renders only when
 * `reason_codes` carries `DOCX_PAGE_CUT_AT_LOOP`, otherwise `null`. Never
 * closable: no `onClose`/dismiss prop exists at all.
 */
export function LoopCutNotice({ outcome }: LoopCutNoticeProps) {
  const { t } = useTranslation()

  if (!outcome.reason_codes.includes('DOCX_PAGE_CUT_AT_LOOP')) {
    return null
  }

  return (
    <Alert variant="warning">
      <AlertTriangle aria-hidden="true" className="size-4" />
      <AlertDescription>{t('domainComponents.loopCutNotice.text')}</AlertDescription>
    </Alert>
  )
}
