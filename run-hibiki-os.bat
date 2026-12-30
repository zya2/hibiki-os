@echo off
rem HibikiOS v0.4.1 QEMU launcher
setlocal
cd /d %~dp0
title HibikiOS v0.4.1

set QEMU=
for /f "delims=" %%F in ('where qemu-system-x86_64.exe 2^>nul') do if not defined QEMU set QEMU=%%F
if not defined QEMU if exist "C:\Program Files\qemu\qemu-system-x86_64.exe" set QEMU=C:\Program Files\qemu\qemu-system-x86_64.exe
if not defined QEMU (
  echo QEMU not found.
  echo Install it with:  winget install SoftwareFreedomConservancy.QEMU
  echo Then run this file again.
  pause
  exit /b 1
)
for %%F in ("%QEMU%") do set QEMU_DIR=%%~dpF
echo QEMU: %QEMU%

rem Prefer firmware bundled with this zip (known-good pair)
set CODE=%QEMU_DIR%share\edk2-x86_64-code.fd
set VARS_SRC=%QEMU_DIR%share\edk2-x86_64-vars.fd
if exist OVMF_CODE.fd set CODE=OVMF_CODE.fd
if exist OVMF_VARS_TEMPLATE.fd set VARS_SRC=OVMF_VARS_TEMPLATE.fd
if not exist "%CODE%" (
  echo UEFI firmware not found: %CODE%
  dir "%QEMU_DIR%share" | findstr /i "edk2 ovmf"
  pause
  exit /b 1
)
echo FIRMWARE: %CODE%

if not exist hibiki-os-usb.img (
  echo hibiki-os-usb.img is not in this folder.
  echo Please extract the whole zip and run the .bat inside the folder.
  pause
  exit /b 1
)
if not exist music (
  echo music folder is missing. Creating an empty one.
  echo Put your MP3 / FLAC / WAV / MP4 files into the music folder.
  mkdir music
)
if not exist usb-music (
  echo usb-music folder is missing. Creating an empty one.
  echo Files in usb-music appear as a virtual USB memory stick.
  mkdir usb-music
)

rem Writable copy of UEFI variables (settings / resume position saved here)
if not exist OVMF_VARS.fd (
  if exist "%VARS_SRC%" copy "%VARS_SRC%" OVMF_VARS.fd >nul
)
if not exist OVMF_VARS.fd (
  echo vars template not found, creating empty 4MB vars file
  fsutil file createnew OVMF_VARS.fd 4194304 >nul
)
if not exist OVMF_VARS.fd (
  echo Could not create OVMF_VARS.fd in this folder.
  echo Try moving the folder to Desktop or Documents.
  pause
  exit /b 1
)

echo Starting HibikiOS v0.4.1 in QEMU...
echo Your music: put MP3/FLAC/WAV/MP4 files in the music folder (subfolders OK).
echo Virtual USB stick: files in the usb-music folder join the library too.
echo Mouse: click / double-click / drag sliders / wheel.
echo Keys: Up/Down select, Enter play, Space pause, N/B next/prev,
echo       R repeat, S shuffle, G grouping, V ambience layer, M mode,
echo       [ ] cool/warm, P settings, T sleep timer, D dim
"%QEMU%" -machine q35 -m 512M -vga std -serial stdio ^
  -drive if=pflash,format=raw,readonly=on,file="%CODE%" ^
  -drive if=pflash,format=raw,file=OVMF_VARS.fd ^
  -drive id=bootdisk,format=raw,file=hibiki-os-usb.img,if=none ^
  -device ide-hd,drive=bootdisk,bootindex=0 ^
  -device ich9-ahci,id=ahci ^
  -drive id=musicdisk,format=raw,file=fat:rw:music,if=none ^
  -device ide-hd,drive=musicdisk,bus=ahci.0,bootindex=1 ^
  -device qemu-xhci,id=xhci ^
  -device usb-tablet,bus=xhci.0 ^
  -drive id=usbstick,format=raw,file=fat:rw:usb-music,if=none ^
  -device usb-storage,drive=usbstick,bus=xhci.0 ^
  -audiodev dsound,id=snd0 ^
  -device intel-hda,id=hda ^
  -device hda-output,audiodev=snd0
echo.
echo QEMU exited (code %ERRORLEVEL%).
pause
endlocal
