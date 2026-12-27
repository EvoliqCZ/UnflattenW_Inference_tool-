#!/usr/bin/env bash
# Shared terminal copy. Browser language is selected independently in the UI.
case "${UNFLATTEN_APP_LANG:-${LC_ALL:-${LC_MESSAGES:-${LANG:-en}}}}" in
    sk|sk_*|sk-*) UNFLATTEN_LAUNCH_LANGUAGE=sk ;;
    *) UNFLATTEN_LAUNCH_LANGUAGE=en ;;
esac
message() {
    local english slovak
    case "$1" in
        unsupported_path)
            english='The path contains unsupported characters. Use a regular folder; spaces are allowed.'
            slovak='Cesta obsahuje nepodporované znaky. Použite bežný priečinok; medzery sú povolené.' ;;
        invalid_port) english='Invalid port.'; slovak='Neplatný port.' ;;
        invalid_saved_port) english='Invalid saved port.'; slovak='Neplatný uložený port.' ;;
        missing_port) english='The saved configuration has no port.'; slovak='V uloženej konfigurácii chýba port.' ;;
        invalid_hf_token) english='Invalid Hugging Face token format.'; slovak='Neplatný formát Hugging Face tokenu.' ;;
        local_data) english='Local data: '; slovak='Lokálne dáta: ' ;;
        docker_consent_required)
            english='The PDF sandbox needs the local Docker socket. After reviewing this access, enable UNFLATTEN_ACCEPT_ROOTFUL_SOCKET=1.'
            slovak='PDF sandbox potrebuje lokálny Docker socket. Po oboznámení sa s prístupom povoľte UNFLATTEN_ACCEPT_ROOTFUL_SOCKET=1.' ;;
        docker_consent_prompt)
            english='The PDF sandbox uses the Docker socket. The worker can therefore control Docker on this computer.
Allow this mode on your trusted computer? [yes/N]: '
            slovak='PDF sandbox používa Docker socket. Worker tým môže ovládať Docker na tomto počítači.
Povoliť tento režim na vašom dôveryhodnom počítači? [ano/N]: ' ;;
        docker_consent_denied) english='Docker socket access was not allowed.'; slovak='Prístup k Docker socketu nebol povolený.' ;;
        gpu_prepare) english='The model will be prepared on the GPU automatically.'; slovak='Model sa automaticky pripraví v GPU.' ;;
        install_docker) english='Install Docker Engine, Compose and NVIDIA Container Toolkit.'; slovak='Nainštalujte Docker Engine, Compose a NVIDIA Container Toolkit.' ;;
        docker_unavailable) english='Docker is not available. Check that it is running and your account has access.'; slovak='Docker nie je dostupný. Skontrolujte jeho spustenie a oprávnenia.' ;;
        missing_compose) english='The Docker Compose plugin is missing.'; slovak='Chýba Docker Compose plugin.' ;;
        gpu_unavailable) english='An NVIDIA GPU is not available. This version requires a CUDA GPU; there is no CPU mode.'; slovak='NVIDIA GPU nie je dostupná. Táto verzia potrebuje CUDA GPU; CPU režim sa nepoužije.' ;;
        preparing) english='Preparing the application. The first build and model download may take a while.'; slovak='Pripravujem aplikáciu. Prvé zostavenie a stiahnutie modelu môže trvať dlhšie.' ;;
        sandbox_unverified) english='Cannot verify the built PDF sandbox image.'; slovak='Nie je možné overiť zostavený obraz PDF sandboxu.' ;;
        not_configured) english='The application has not been configured yet.'; slovak='Aplikácia ešte nebola nastavená.' ;;
        usage) english='Usage: ./Start.sh [start|restart|configure|status|logs|stop|reset-password]'; slovak='Použitie: ./Spustit.sh [start|restart|configure|status|logs|stop|reset-password]' ;;
        invalid_option) english='Invalid value:'; slovak='Neplatná hodnota:' ;;
        allowed) english='Allowed:'; slovak='Povolené:' ;;
        dense_only_cache)
            english='UNFLATTEN_KV_CACHE_MODE=bf16_dynamic is for Dense 1.0 only: not with a MoE package on this computer, not with the n-gram speed-up.'
            slovak='UNFLATTEN_KV_CACHE_MODE=bf16_dynamic je iba pre Dense 1.0: nie s balíkom MoE na tomto počítači a nie so zrýchlením n-gram.' ;;
        remove_option) english='Nothing was changed. To remove the value:'; slovak='Nič sa nezmenilo. Hodnotu odstránite takto:' ;;
        restart_command) english='./Start.sh restart'; slovak='./Spustit.sh restart' ;;
        outdated)
            english='The running application does not match this folder or these settings. Let a running conversion finish, then run ./Start.sh restart. Differences:'
            slovak='Bežiaca aplikácia nezodpovedá tomuto priečinku alebo týmto nastaveniam. Nechajte dobehnúť rozbehnutý prevod a potom spustite ./Start.sh restart. Rozdiely:' ;;
        press_enter) english='Press Enter to close.'; slovak='Zatvorte klávesom Enter.' ;;
        up_failed)
            english='Docker could not start the application; its message is above. If the port is taken, give another one: UNFLATTEN_APP_PORT=8422 ./Start.sh'
            slovak='Docker nedokázal spustiť aplikáciu; jeho správa je vyššie. Ak je port obsadený, zadajte iný: UNFLATTEN_APP_PORT=8422 ./Spustit.sh' ;;
        changed_version) english='application version'; slovak='verzia aplikácie' ;;
        changed_models) english='model list'; slovak='zoznam modelov' ;;
        missing_catalog) english='The model list is missing from the application folder:'; slovak='V priečinku aplikácie chýba zoznam modelov:' ;;
        waiting)
            english='Waiting for the model. The first start downloads it; you can set your password in the browser already. Ctrl-C leaves the application running.'
            slovak='Čakám na model. Prvé spustenie ho stiahne; heslo si v prehliadači môžete nastaviť už teraz. Ctrl-C nechá aplikáciu bežať.' ;;
        ready) english='The model is ready.'; slovak='Model je pripravený.' ;;
        worker_restarts) english='The model process keeps restarting. Restarts:'; slovak='Proces modelu sa stále reštartuje. Počet reštartov:' ;;
        worker_stopped) english='The model process stopped.'; slovak='Proces modelu sa zastavil.' ;;
        wait_limit) english='Not ready yet; a slow download may still be running (./Start.sh logs). Waited:'; slovak='Model ešte nie je pripravený; pomalé sťahovanie môže stále bežať (./Spustit.sh logs). Čakalo sa:' ;;
        not_ready) english='The last lines of the model process are above. The model is not ready.'; slovak='Vyššie sú posledné riadky procesu modelu. Model nie je pripravený.' ;;
        shortcut_ready) english='The Unflatten W 1.1 launcher is ready in the applications menu.'; slovak='Spúšťač Unflatten W 1.1 je pripravený v ponuke aplikácií.' ;;
        *) printf 'Unknown launcher message: %s' "$1" >&2; return 1 ;;
    esac
    if [[ "$UNFLATTEN_LAUNCH_LANGUAGE" == sk ]]; then printf '%s' "$slovak"; else printf '%s' "$english"; fi
}
