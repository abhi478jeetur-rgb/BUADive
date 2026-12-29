# BUA Dive ko bina setup EXE banaye, seedha repo se chalao.
# Pehli baar compile me kuchh minute lagenge. Uske baad sirf badla hua
# hissa banta hai, isliye app jaldi khulta hai.
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
        Write-Host ''
        Write-Host 'Rust nahi mila. BUA Dive chalane ke liye pehle Rust lagana hoga:'
        Write-Host '  1. https://rustup.rs kholo'
        Write-Host '  2. rustup-init.exe download karke chalao, default option rakho'
        Write-Host '  3. Phir ye script dobara chalao'
        Write-Host ''
        Write-Host 'Agar Rust laga hai phir bhi ye dikhe, to naya terminal kholo'
        Write-Host 'taaki PATH taaza ho jaye.'
        exit 1
    }
    Write-Host 'BUA Dive ban raha hai (pehli baar samay lagega)...'
    # Debug build: release se tez banta hai, roz ke kaam ke liye kaafi hai.
    # TinyASR pack is build me band nahi hota; pehle voice istemal par
    # app khud ek baar le aata hai. API key wala raasta bina download chalta hai.
    cargo run -p buadive-app --bin buadive -- @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
