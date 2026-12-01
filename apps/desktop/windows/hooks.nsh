; Clamor's NSIS installer hooks (tauri.windows.conf.json: bundle.windows.nsis.installerHooks).

; Before copying files: end any clamor-node.exe running from this install. It keeps
; vulkan-1.dll (and itself) open, so overwriting them failed with "Error opening file for
; writing" until it had exited. The app stops it before starting an update; this also covers
; running the installer by hand while Clamor is open, and a GPU probe still finishing.
; Only processes started from $INSTDIR are touched (not a clamor-node someone runs elsewhere).
!macro NSIS_HOOK_PREINSTALL
  nsExec::Exec `powershell -NoProfile -NonInteractive -Command "Get-Process -Name clamor-node -ErrorAction SilentlyContinue | Where-Object { $$_.Path -like '$INSTDIR\*' } | Stop-Process -Force"`
  Pop $0
  Sleep 1000
!macroend
