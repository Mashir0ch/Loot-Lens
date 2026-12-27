// zig cc -target x86_64-windows-gnu -Os -s -municode -Wl,--subsystem,windows updater.c -o Updater.exe
#include <windows.h>
#include <wchar.h>
int WINAPI wWinMain(HINSTANCE instance, HINSTANCE prev, PWSTR args, int show) {
    wchar_t root[MAX_PATH], python[MAX_PATH];
    DWORD n = GetModuleFileNameW(NULL, root, MAX_PATH);
    if (n && n < MAX_PATH - 20 && wcsrchr(root, L'\\')) {
        *wcsrchr(root, L'\\') = 0;
        wcscpy(python, root);
        wcscat(python, L"\\python\\pythonw.exe");
        wchar_t cmd[] = L"pythonw.exe -I updater.py";
        STARTUPINFOW si = {sizeof(si)};
        PROCESS_INFORMATION pi = {0};
        wchar_t script[MAX_PATH];
        wcscpy(script, root);
        wcscat(script, L"\\updater.py");
        if (GetFileAttributesW(script) != INVALID_FILE_ATTRIBUTES &&
            CreateProcessW(python,cmd,NULL,NULL,FALSE,0,NULL,root,&si,&pi)) {
            CloseHandle(pi.hThread);
            CloseHandle(pi.hProcess);
            return 0;
        }
    }
    MessageBoxW(NULL,L"Поместите Updater.exe рядом с Start.cmd, updater.py и папкой python.",L"PoligonLoot",MB_ICONERROR);
    return 1;
}
