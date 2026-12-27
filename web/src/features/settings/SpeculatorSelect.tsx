import { useTranslation } from 'react-i18next'
import { ProblemError } from '@/api/problem'
import { ProblemMessage } from '@/components/ProblemMessage'
import { Label } from '@/components/ui/label'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useSetSpeculatorMutation, useSettingsQuery, type SpeculatorValue } from './api'

const OPTIONS = [
  { value: 'off', labelKey: 'settings.speculator.off' },
  { value: 'ngram', labelKey: 'settings.speculator.ngram' },
  { value: 'ngram+dflash2', labelKey: 'settings.speculator.ngramDflash2' },
] as const satisfies readonly { value: SpeculatorValue; labelKey: string }[]

/**
 * How the MoE model reads a page. `speculator: null` (a dense model, or no
 * model ready) hides the whole section. The shown value is always the stored
 * one, so a refused save needs no rollback: the settings are read again.
 */
export function SpeculatorSelect() {
  const { t } = useTranslation()
  const speculator = useSettingsQuery().data?.speculator
  const mutation = useSetSpeculatorMutation()

  if (!speculator) {
    return null
  }

  return (
    <section aria-label={t('settings.speculator.label')} className="flex flex-col gap-1.5">
      <Label htmlFor="settings-speculator">{t('settings.speculator.label')}</Label>
      <Select
        value={speculator.value}
        disabled={speculator.locked}
        onValueChange={(next) => {
          // Picking the default stores no choice, so it keeps following a new default.
          mutation.mutate(next === speculator.default ? null : (next as SpeculatorValue))
        }}
      >
        <SelectTrigger id="settings-speculator" className="max-w-xs">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          {OPTIONS.map(({ value, labelKey }) => {
            const offered = speculator.choices.includes(value)
            return (
              <SelectItem key={value} value={value} disabled={!offered}>
                {offered ? t(labelKey) : t('settings.speculator.unavailable', { name: t(labelKey) })}
              </SelectItem>
            )
          })}
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">{t('settings.speculator.hint')}</p>
      {speculator.locked ? <p className="text-xs text-muted-foreground">{t('settings.speculator.locked')}</p> : null}
      {mutation.error === null ? null : mutation.error instanceof ProblemError ? (
        <ProblemMessage problem={mutation.error.problem} context="submit" />
      ) : (
        <p role="alert" className="text-sm text-destructive">
          {t('login.networkError')}
        </p>
      )}
    </section>
  )
}
