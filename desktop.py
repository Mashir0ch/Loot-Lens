import ctypes
from ctypes import wintypes
import sys
import queue
from concurrent.futures import ThreadPoolExecutor
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from decimal import Decimal, InvalidOperation
from PIL import Image, ImageGrab, ImageTk
import numpy as np
from recognition import group_stacks, scan, similar, NAMES, norm, overlaps
import catalog

BG = '#101010'
PANEL = '#191919'
RAISED = '#252525'
WELL = '#1d1d1d'
LINE = '#333333'
INK = '#f6f5f3'
MUTED = '#a5a3a2'
ACCENT = '#ff594e'
ACTIVE = '#382522'
WARN = '#ffcb81'
FONT = 'Segoe UI' if sys.platform == 'win32' else 'DejaVu Sans'
from keys import Shortcuts, ACTIONS, MODS, KEYS


def amount(cents):
    units, change = divmod(cents, 100)
    return f'{units:,}'.replace(',', ' ') + (f',{change:02}' if change else '')


def price(text):
    try:
        raw = ''.join(text.lower().split()).replace(',', '.').removesuffix('₽')
        factor = 1
        for suffix, scale in [('млн',1000000),('кк',1000000),('kk',1000000),('м',1000000),('m',1000000),('тыс',1000),('к',1000),('k',1000)]:
            if raw.endswith(suffix):
                raw, factor = raw[:-len(suffix)],scale
                break
        if not raw.replace('.', '', 1).isdecimal() or len(raw)>24:
            raise ValueError
        value = Decimal(raw)*factor
        if value.is_finite() and 0 <= value <= 10**12 and value*100 == int(value*100):
            return int(value*100)
    except (InvalidOperation, ValueError):
        pass
    raise ValueError('Укажите цену от 0 до 1 трлн, максимум две цифры после запятой.')


def label(parent, text, size=10, color=INK, bold=False):
    return tk.Label(parent, text=text, bg=parent['bg'], fg=color,
                    font=(FONT, size, 'bold' if bold else 'normal'), anchor='w')


def button(parent, text, command, primary=False):
    base = INK if primary else RAISED
    hover = '#dddddd' if primary else '#383838'
    btn = tk.Button(parent,text=text,command=command,font=(FONT,10,'bold' if primary else 'normal'),
                    bg=base,fg='#141414' if primary else INK, disabledforeground='#858382',
                    relief='flat',bd=0,padx=14,pady=8,highlightthickness=0,cursor='hand2',
                    activebackground=hover,activeforeground=BG if primary else INK)
    btn.bind('<Enter>',lambda e:btn.config(bg=hover) if btn['state']!='disabled' else None)
    btn.bind('<Leave>',lambda e:btn.config(bg=base))
    corners(btn,7,parent['bg'])
    return btn


def symbol(kind, size, color=ACCENT):
    """Render scalable line icons without relying on Windows symbol fonts."""
    from PIL import ImageDraw
    img = Image.new('RGBA',(192,192))
    pen = ImageDraw.Draw(img)
    def line(*points, ink=color):
        pen.line([(int(x*8),int(y*8)) for x,y in points],fill=ink,
                 width=5 if kind=='crate' else 14,joint='curve')
    if kind in ('scan','crate'):
        for x,y,s,t in ((2,2,1,1),(22,2,-1,1),(2,22,1,-1),(22,22,-1,-1)):
            line((x+4*s,y),(x,y),(x,y+4*t))
        if kind=='scan':
            line((2,12),(22,12))
    if kind in ('crate','items'):
        pen.polygon([(96,32),(153,63),(153,129),(96,161),(39,129),(39,63)],fill=ACTIVE)
        line((5,8),(12,4),(19,8),(19,16),(12,20),(5,16),(5,8),(12,12),(19,8))
        line((12,12),(12,20))
        line((8.5,6),(15.5,10),(15.5,13))
    if kind=='file':
        line((2,20),(2,5),(9,5),(12,8),(22,8),(22,20),(2,20))
        line((2,11),(22,11))
    if kind=='copy':
        pen.rounded_rectangle((70,68,168,173),radius=15,outline=color,width=13)
        line((5,15),(3,15),(3,3),(15,3),(15,5))
    return ImageTk.PhotoImage(img.resize((size,size),Image.Resampling.LANCZOS))


def decorate(btn, kind, color=INK):
    btn.icon = symbol(kind,19,color)
    btn.config(image=btn.icon,compound='left')


def corners(widget, radius, outside, border=None):
    """Antialiased corner masks. The native Tk button keeps focus and bindings."""
    from PIL import ImageDraw
    n = radius*4
    image = Image.new('RGBA',(2*n,2*n),outside)
    ImageDraw.Draw(image).ellipse((0,0,2*n-1,2*n-1),fill=(0,0,0,0),outline=border,width=4)
    corner = image.crop((0,0,n,n)).resize((radius,radius),Image.Resampling.LANCZOS)
    for x,y,anchor in ((0,0,'nw'),(0,1,'sw'),(1,1,'se'),(1,0,'ne')):
        photo = ImageTk.PhotoImage(corner)
        part = tk.Label(widget,image=photo,bd=0,highlightthickness=0,bg=widget['bg'])
        part.photo = photo
        part.place(relx=x,rely=y,anchor=anchor,bordermode='outside')
        if isinstance(widget,tk.Button):
            part.bind('<Button-1>',lambda e:widget.invoke())
        corner = corner.transpose(Image.Transpose.ROTATE_90)


# Poligon tempo/brand.webp. Embed a small PNG for compatibility with the
# existing updater, which checks an exact list of files.
BRAND = (
    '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'
    'X43h/x/LK7xyQ/H7ZgAAAABJRU5ErkJggg=='
)


def preview(parent, image, limit):
    thumb = image.copy()
    thumb.thumbnail(limit)
    photo = ImageTk.PhotoImage(thumb)
    panel = tk.Label(parent, image=photo, bg=parent['bg'])
    panel.photo = photo
    return panel


def snapshot():
    x = y = 0
    if sys.platform == 'win32':
        user = ctypes.windll.user32
        x, y = user.GetSystemMetrics(76), user.GetSystemMetrics(77)
    return ImageGrab.grab(all_screens=True).convert('RGB'), x, y


def rectangle(root, image, x, y, callback, full=True):
    win = tk.Toplevel(root, bg=BG)
    if full:
        win.overrideredirect(True)
        win.attributes('-topmost', True)
        win.geometry(f'{image.width}x{image.height}+0+0')
        thumb = image
    else:
        win.title('Обведи одну карточку целиком  ·  Esc для выхода')
        thumb = image.copy()
        thumb.thumbnail((root.winfo_screenwidth()-80, root.winfo_screenheight()-120))
        win.transient(root)
    canvas = tk.Canvas(win, highlightthickness=0, width=thumb.width, height=thumb.height, cursor='crosshair')
    canvas.pack()
    photo = ImageTk.PhotoImage(thumb)
    canvas.photo = photo
    canvas.create_image(0,0,image=photo,anchor='nw')
    if full:
        canvas.create_rectangle(18,18,415,56,fill=BG,outline=ACCENT,tags='hint')
        canvas.create_text(32,37,anchor='w',text='Обведи предметы мышью    ·    Esc для отмены',
                           font=(FONT,11),fill=INK,tags='hint')
    start = []

    def finish(crop=None, bounds=None):
        win.destroy()
        root.deiconify()
        root.lift()
        callback(crop, bounds)

    def press(e):
        start[:] = [e.x, e.y]
        canvas.delete('hint')

    def move(e):
        if start:
            canvas.delete('box')
            canvas.create_rectangle(*start, e.x, e.y, outline=ACCENT, width=2, tags='box')

    def release(e):
        if not start:
            return
        left, right = sorted((start[0], min(thumb.width, max(0,e.x))))
        top, bottom = sorted((start[1], min(thumb.height, max(0,e.y))))
        if min(right-left, bottom-top) < 14:
            return
        bounds = tuple(round(v*scale) for v,scale in zip((left,top,right,bottom),
                       [image.width/thumb.width, image.height/thumb.height]*2))
        finish(image.crop(bounds), bounds)

    canvas.bind('<Button-1>', press)
    canvas.bind('<B1-Motion>', move)
    canvas.bind('<ButtonRelease-1>', release)
    win.bind('<Escape>', lambda e:finish())
    win.protocol('WM_DELETE_WINDOW', finish)
    win.update_idletasks()
    if full and sys.platform == 'win32':
        handle = wintypes.HWND(int(win.wm_frame(),16))
        ctypes.windll.user32.SetWindowPos(handle, -1, x, y, image.width, image.height, 0x0040)
    win.grab_set()
    win.focus_force()


REPORT_URL = "https://poligonloot-reports.poligonsz.workers.dev/report"


def report_png(image):
    import base64, io
    clean = image.convert('RGB')
    clean.info.clear()
    clean.thumbnail((8192,8192))
    while True:
        stream = io.BytesIO()
        clean.save(stream,'PNG')
        size = stream.tell()
        if size <= 1500000:
            return base64.b64encode(stream.getvalue()).decode('ascii')
        if clean.mode=='RGB':
            # Reduce colours before sacrificing detail in small counters.
            clean = clean.quantize(256,method=Image.Quantize.FASTOCTREE)
        else:
            factor = min(.9,(1400000/size)**.5)
            clean = clean.resize(tuple(max(1,int(n*factor)) for n in clean.size))


USE_WINHTTP = sys.platform == 'win32'


class ReportTransportError(OSError):
    def __init__(self, stage, code):
        super().__init__(code,stage)
        self.stage = stage
        self.code = code


def windows_report(payload=None):
    """Use Windows proxy discovery and Schannel. A probe sends HEAD with no body."""
    import ctypes as ct
    from ctypes import c_uint32 as DWORD, c_void_p as HANDLE, c_wchar_p as STRING
    from urllib.parse import urlsplit
    from updater import VERSION

    url = urlsplit(REPORT_URL)
    if url.scheme!='https' or not url.hostname or url.username is not None or url.path!='/report':
        raise ValueError('HTTPS report endpoint required')
    api = ct.WinDLL('winhttp.dll',use_last_error=True,winmode=0x800)
    handles = []

    def call(name, types, *args, handle=False):
        fn = getattr(api,'WinHttp'+name)
        fn.argtypes = types
        fn.restype = HANDLE if handle else ct.c_int
        result = fn(*args)
        if not result:
            raise ReportTransportError(name,ct.get_last_error())
        if handle:
            handles.append(result)
        return result

    try:
        # WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, synchronous on the upload thread.
        session = call('Open',[STRING,DWORD,STRING,STRING,DWORD],
                       'PoligonLoot/'+VERSION,4,None,None,0,handle=True)
        call('SetTimeouts',[HANDLE]+[ct.c_int]*4,session,10000,15000,45000,45000)
        host = call('Connect',[HANDLE,STRING,ct.c_ushort,DWORD],
                    session,url.hostname,url.port or 443,0,handle=True)
        method = 'HEAD' if payload is None else 'POST'
        request = call('OpenRequest',[HANDLE,STRING,STRING,STRING,STRING,HANDLE,DWORD],
                       host,method,url.path,None,None,None,0x00800000,handle=True)
        # WINHTTP_OPTION_REDIRECT_POLICY = NEVER. Keep all TLS checks enabled.
        never = DWORD(0)
        call('SetOption',[HANDLE,DWORD,HANDLE,DWORD],request,88,ct.byref(never),ct.sizeof(never))
        headers = 'Accept: application/json\r\n'
        if payload is not None:
            headers += 'Content-Type: application/json\r\n'
        length = len(payload or b'')
        # Never replay a request, including ERROR_WINHTTP_RESEND_REQUEST.
        call('SendRequest',[HANDLE,STRING,DWORD,ct.c_char_p,DWORD,DWORD,ct.c_size_t],
             request,headers,len(headers),payload,length,length,0)
        call('ReceiveResponse',[HANDLE,HANDLE],request,None)
        status = DWORD()
        size = DWORD(ct.sizeof(status))
        call('QueryHeaders',[HANDLE,DWORD,STRING,HANDLE,HANDLE,HANDLE],
             request,0x20000000 | 19,None,ct.byref(status),ct.byref(size),None)
        if payload is None or status.value!=200:
            return status.value,b''
        body = bytearray()
        buf = ct.create_string_buffer(1025)
        received = DWORD()
        while len(body)<=1024:
            call('ReadData',[HANDLE,HANDLE,DWORD,HANDLE],
                 request,buf,1025-len(body),ct.byref(received))
            if not received.value:
                return status.value,bytes(body)
            body.extend(buf.raw[:received.value])
        raise ValueError('Oversized confirmation')
    finally:
        api.WinHttpCloseHandle.argtypes = [HANDLE]
        for handle in reversed(handles):
            api.WinHttpCloseHandle(handle)


def report_probe():
    """No selection, prices, consent changes or issue creation."""
    try:
        status,_ = windows_report()
        detail = {
            404: 'Ожидаемый ответ на HEAD. Сервер доступен по HTTPS.',
            403: 'Сервер отклонил запрос HEAD.',
            407: 'Прокси требует входа.',
        }.get(status,'Получен ответ на HEAD.')
        return f'WinHTTP HEAD /report: HTTP {status}. {detail} Отправка POST не проверялась.'
    except Exception as exc:
        return report_error(exc)


def post_report(data):
    """One verified POST. Never forward a screenshot to a redirect target."""
    import json, ssl
    from urllib.request import Request, build_opener, HTTPSHandler, HTTPRedirectHandler
    from updater import VERSION

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    if not REPORT_URL.startswith('https://'):
        raise ValueError('HTTPS required')
    payload = json.dumps(data,separators=(',',':')).encode('utf-8')
    if USE_WINHTTP:
        from urllib.error import HTTPError
        status,body = windows_report(payload)
        if status!=200:
            raise HTTPError(REPORT_URL,status,'Report rejected',{},None)
    else:
        request = Request(REPORT_URL,payload,method='POST',headers={
            'Content-Type':'application/json', 'Content-Length':str(len(payload)),
            'Accept':'application/json', 'User-Agent':'PoligonLoot/'+VERSION})
        context = ssl.create_default_context()
        if ssl.HAS_ALPN:
            context.set_alpn_protocols(['http/1.1'])
        opener = build_opener(HTTPSHandler(context=context),NoRedirect())
        with opener.open(request,timeout=45) as response:
            body = response.read(1025)
    if len(body)>1024:
        raise ValueError('Oversized confirmation')
    reply = json.loads(body)
    number = reply.get('number') if isinstance(reply,dict) else None
    if type(number) is not int or number < 1:
        raise ValueError('No report number')
    return number


def report_error(exc):
    """Do not expose proxy credentials, file names, server bodies or certificate data."""
    import ssl, socket
    from urllib.error import HTTPError, URLError
    from urllib.request import getproxies

    if isinstance(exc,ReportTransportError):
        code = exc.code
        message = {12002:'Истекло время ожидания.',12007:'Не найден адрес сервера (DNS).',
                   12029:'Не удалось соединиться с сервером.',12030:'Соединение прервано.',
                   12037:'Проверь срок сертификата и часы Windows.',
                   12038:'Имя сервера не совпадает с сертификатом.',
                   12045:'Windows не доверяет центру сертификации.',
                   12175:'Ошибка проверки защищённого соединения TLS или сертификата.',
                   12157:'Ошибка защищённого соединения TLS.',
                   12166:'Ошибка настройки прокси.',12167:'Недоступен сценарий прокси.',
                   12180:'Не удалось найти настройки прокси.'}.get(code,'Сетевая ошибка.')
        return f'{message} (WinHTTP {code}, {exc.stage})'
    if isinstance(exc,HTTPError):
        if 300<=exc.code<400:
            return f'Сервер перенаправил запрос (HTTP {exc.code}). Снимки дальше не отправлены.'
        return {403:'Доступ к отправке отчёта запрещён (HTTP 403).',
                407:'Прокси требует авторизации (HTTP 407).',
                429:'Лимит отправок. Подожди минуту.',
                413:'Сервер отклонил размер снимка.',
                502:'Сбой при записи отчёта в GitHub.',
                503:'Сервис отчётов временно недоступен.'}.get(exc.code,f'Сервер вернул HTTP {exc.code}.')
    reason = exc.reason if isinstance(exc,URLError) else exc
    if isinstance(reason,TimeoutError):
        return 'Сервер не ответил вовремя. Отчёт мог дойти.'
    if isinstance(reason,ssl.SSLError):
        try:
            hint = ' Для HTTPS настроен прокси.' if getproxies().get('https') else ''
        except OSError:
            hint = ''
        if isinstance(reason,ssl.SSLCertVerificationError):
            code = getattr(reason,'verify_code',None)
            marker = f' (TLS, код {code})' if type(code) is int else ' (TLS)'
            check = {9:'Проверь дату и время.',10:'Проверь дату и время.',
                     62:'Имя сервера не совпадает с сертификатом.'}.get(
                         code,'Проверь доверенные сертификаты Windows.')
            return 'Не удалось проверить сертификат'+marker+'. '+check+hint
        cause = getattr(reason,'reason',None)
        if isinstance(reason,(ssl.SSLEOFError,ssl.SSLZeroReturnError)) or cause=='UNEXPECTED_EOF_WHILE_READING':
            return 'Соединение TLS оборвалось до подтверждения. Отчёт мог дойти.'+hint
        detail = {'WRONG_VERSION_NUMBER':'Неверная версия протокола TLS.',
                  'TLSV1_ALERT_PROTOCOL_VERSION':'Сервер отклонил версию TLS.',
                  'SSLV3_ALERT_HANDSHAKE_FAILURE':'Не удалось согласовать параметры TLS.',
                  'TLSV1_ALERT_INTERNAL_ERROR':'Получено сообщение о внутренней ошибке TLS.'}
        code = getattr(reason,'errno',None)
        marker = f' (код {code})' if type(code) is int else ''
        return detail.get(cause,'Ошибка TLS'+marker+'. Номер отчёта не получен.')+hint
    if isinstance(reason,socket.gaierror):
        return 'Не найден адрес сервера (DNS).'
    if isinstance(reason,OSError) and str(reason).startswith('Tunnel connection failed: 407'):
        return 'Прокси требует авторизации (HTTP 407).'
    if isinstance(reason,(ConnectionResetError,ConnectionAbortedError,BrokenPipeError)):
        return 'Соединение прервано до подтверждения. Отчёт мог дойти.'
    if isinstance(exc,(URLError,ConnectionError)):
        return 'Нет соединения с сервером отчётов.'
    if isinstance(reason,ValueError):
        return 'Нет номера отчёта в ответе. Отчёт мог дойти.'
    return f'Отправка не подтверждена ({type(exc).__name__}).'


def save_feedback(original, rows, totals, remote=False):
    from datetime import datetime
    from pathlib import Path
    from PIL import ImageDraw, ImageFont
    import tempfile
    import os

    folder = Path(__file__).resolve().parent/'Скрины'
    if not remote:
        folder.mkdir(exist_ok=True)
    font_path = (str(Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts/segoeui.ttf')
                 if sys.platform == 'win32' else 'DejaVuSans.ttf')
    font = ImageFont.truetype(font_path,18)
    small = ImageFont.truetype(font_path,14)
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    report = Image.new('RGB',(1120,240+max(1,len(rows))*68),BG)
    draw = ImageDraw.Draw(report)
    draw.text((22,15),'PoligonLoot 2.54   /   '+stamp,font=font,fill=ACCENT)
    headings = ('Предмет','Штук','Цена, ₽','Сумма, ₽')
    def line(y, values, child=False):
        for i,(x,text) in enumerate(zip((110,620,840,1096),values)):
            if not i and child:
                x += 24
            face = font
            limit = (360,125,205,245)[i]
            while face.getlength(text)>limit and face.size>12:
                face = face.font_variant(size=face.size-1)
            while face.getlength(text)>limit:
                text = text[:-2]+'…'
            draw.text((x,y),text,font=face,fill=MUTED if child else INK,
                      anchor='lt' if i==0 else 'rt')
    line(55,headings)
    if not rows:
        draw.text((22,100),'Предметы не найдены',font=font,fill=WARN)
    for i,(image,values,child) in enumerate(rows):
        y = 85+i*68
        draw.rectangle((0,y,1119,y+65),fill=PANEL)
        icon = image.copy()
        icon.thumbnail((78,56))
        report.paste(icon,(14+(78-icon.width)//2,y+(66-icon.height)//2))
        line(y+11,values,child)
        draw.text((134 if child else 110,y+38),values[4],font=small,fill=MUTED)
    for i,(discount,cents) in enumerate(totals.items()):
        title = f'−{discount}%' if discount else 'Итого'
        draw.text((1096,report.height-128+38*i),title+'    '+amount(cents)+' ₽',
                  font=font,fill=INK if discount else ACCENT,anchor='rt')
    if remote:
        from updater import VERSION
        return post_report(dict(version=VERSION,selection=report_png(original),result=report_png(report)))
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        original.save(path/'1-Выделение.png')
        report.save(path/'2-Результат.png')
        path.rename(folder/stamp)


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='PoligonOCR')
        # A slow upload must not queue new scans behind its network timeout.
        self.uploads = ThreadPoolExecutor(max_workers=1, thread_name_prefix='PoligonReport')
        self.pending = None
        root.protocol('WM_DELETE_WINDOW',self.close)
        self.keys = Shortcuts(self.events)
        self.grid = None
        self.teaching = False
        self.stacks = []
        self.group_members = {}
        self.groups = {}
        self.image = None
        self.selecting = False
        self.version = 0
        self.reading = False
        root.title('PoligonLoot 2.54')
        root.configure(bg=BG)
        root.option_add('*Font', (FONT,10))
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Treeview',background=PANEL,fieldbackground=PANEL,foreground=INK,
                        rowheight=42,font=(FONT,10),borderwidth=0,lightcolor=PANEL,
                        darkcolor=PANEL,bordercolor=PANEL)
        style.map('Treeview',background=[('selected',ACTIVE)],foreground=[('selected',INK)])
        style.configure('Treeview.Heading',background=WELL,foreground=MUTED,
                        font=(FONT,10),padding=9,relief='flat',
                        lightcolor=WELL,darkcolor=WELL,bordercolor=WELL)
        style.map('Treeview.Heading',background=[('active',WELL)])
        style.configure('Vertical.TScrollbar',background=LINE,troughcolor=PANEL,
                        bordercolor=PANEL,arrowcolor=MUTED,lightcolor=LINE,darkcolor=LINE)
        style.map('Vertical.TScrollbar',background=[('active','#505050')])
        for item in ('TEntry','TCombobox'):
            style.configure(item,fieldbackground='#161616',foreground=INK,padding=6,
                            background=WELL,arrowcolor=MUTED,insertcolor=INK,
                            lightcolor=LINE,darkcolor=LINE,bordercolor=LINE)
            style.map(item,fieldbackground=[('readonly',WELL)],bordercolor=[('focus',ACCENT)],
                      foreground=[('readonly',INK)])
        root.option_add('*TCombobox*Listbox.background',PANEL)
        root.option_add('*TCombobox*Listbox.foreground',INK)
        root.option_add('*TCombobox*Listbox.selectBackground',ACTIVE)
        import base64, io
        mark = Image.open(io.BytesIO(base64.b64decode(BRAND)))
        self.logo = ImageTk.PhotoImage(mark.resize((52,52),Image.Resampling.LANCZOS))
        root.iconphoto(True,self.logo)
        header = tk.Frame(root,bg=BG)
        header.pack(fill='x')
        tk.Label(header,image=self.logo,bg=BG).pack(side='left',padx=(16,2),pady=6)
        label(header,'PoligonLoot',17,INK,True).pack(side='left',padx=(0,30))
        tab = tk.Frame(header,bg=BG)
        tab.pack(side='left',fill='y',padx=8)
        tk.Frame(tab,height=2,bg=ACCENT).pack(side='bottom',fill='x')
        title = label(tab,'Оценка',10,INK)
        decorate(title,'items')
        title.pack(expand=True)
        for text,action in [('Мои предметы',self.library),('Ещё ▾',self.more_menu)]:
            nav = tk.Button(header,text=text,command=action,bg=BG,fg='#c1bfbe',bd=0,
                            cursor='hand2',relief='flat',highlightthickness=0,padx=15,
                            activebackground=RAISED,activeforeground=INK)
            nav.bind('<Enter>',lambda e:e.widget.config(bg=PANEL))
            nav.bind('<Leave>',lambda e:e.widget.config(bg=BG))
            nav.pack(side='left',fill='y')
            self.more = nav
        label(header,'STALZONE',9,MUTED).pack(side='right',padx=22)
        tk.Frame(root,height=1,bg=LINE).pack(fill='x')
        top = tk.Frame(root,bg=BG)
        top.pack(fill='x',padx=18,pady=10)
        self.capture_button = button(top,'Выделить область',self.capture,True)
        decorate(self.capture_button,'scan','#141414')
        self.capture_button.pack(side='left')
        load = button(top,'Открыть файл',self.open_file)
        decorate(load,'file')
        load.pack(side='left',padx=9)
        self.stats = label(top,'',10,MUTED)
        self.stats.pack(side='right')
        self.update_keys()
        top.update_idletasks()
        minimum = min(root.winfo_screenwidth()-20,max(780,top.winfo_reqwidth()+190))
        root.minsize(minimum,505)
        root.geometry(f'{max(minimum,min(890,root.winfo_screenwidth()-20))}x{min(600,root.winfo_screenheight()-90)}')
        summary = tk.Frame(root,bg=BG)
        summary.pack(side='bottom',fill='x',padx=18,pady=(0,16))
        footer = tk.Frame(root,bg=BG)
        footer.pack(side='bottom',fill='x',padx=18,pady=6)
        footer.columnconfigure(0,weight=1)
        self.review = None
        self.pending_reports = {}
        self.feedback = tk.Frame(footer,bg=BG)
        self.feedback.grid(row=0,column=1,sticky='e')
        self.question = label(self.feedback,'Всё верно?',10)
        self.question.pack(side='left')
        self.yes = button(self.feedback,'✓',lambda:self.rate(True))
        self.no = button(self.feedback,'✗',lambda:self.rate(False))
        for control,color in ((self.yes,INK),(self.no,ACCENT)):
            control.config(fg=color,padx=11,pady=3,
                           font=('Segoe UI Symbol' if sys.platform=='win32' else FONT,13))
        self.feedback.grid_remove()
        self.totals = {}
        self.copy_buttons = {}
        self.copy_timer = None
        for col,discount in enumerate((0,2,5)):
            summary.columnconfigure(col,weight=1,uniform='totals')
            panel = tk.Frame(summary,bg=PANEL,highlightthickness=1,
                             highlightbackground=LINE if discount else '#764039')
            corners(panel,15,BG,panel['highlightbackground'])
            panel.grid(row=0,column=col,sticky='nsew',padx=(5 if col else 0,5 if col<2 else 0))
            title = f'После вычета {discount}%' if discount else 'Итого'
            label(panel,title,10,MUTED,True).pack(anchor='w',padx=13,pady=(10,0))
            value = label(panel,'0 ₽',17,INK if discount else ACCENT,True)
            value.pack(anchor='w',padx=13,pady=(2,7))
            copy = button(panel,'Копировать',lambda d=discount:self.copy_total(d))
            decorate(copy,'copy',MUTED)
            copy.config(pady=5)
            copy.pack(fill='x',padx=12,pady=(0,11))
            self.totals[discount] = value
            self.copy_buttons[discount] = copy
        self.message = label(footer,'',10,MUTED)
        self.message.bind('<Configure>',lambda e:self.message.config(wraplength=max(200,e.width-8)))
        self.message.grid(row=0,column=0,sticky='ew')
        self.frame = tk.Frame(root,bg=PANEL,highlightbackground=LINE,highlightthickness=1)
        corners(self.frame,15,BG,LINE)
        self.frame.pack(fill='both',expand=True,padx=18)
        self.frame.config(padx=10,pady=6)
        self.empty = tk.Frame(self.frame,bg=PANEL)
        self.crate = symbol('crate',76)
        tk.Label(self.empty,image=self.crate,bg=PANEL).pack(pady=(0,8))
        self.empty_label = label(self.empty,'',15,INK,True)
        self.empty_label.pack()
        self.empty_help = label(self.empty,'',10,MUTED)
        self.empty_help.pack(pady=5)
        self.table = ttk.Treeview(self.frame, columns=('item','qty','unit','cost','note'),
                                  displaycolumns=('item','qty','unit','cost'),selectmode='browse')
        for col,title,width,anchor in [('#0','',100,'center'),('item','Предмет',228,'w'),
                ('qty','Штук',85,'center'),('unit','Цена, ₽',115,'e'),('cost','Сумма, ₽',134,'e')]:
            self.table.heading(col,text=title,anchor=anchor)
            self.table.column(col,width=width,anchor=anchor,stretch=col in ('item','cost'))
        self.bar = ttk.Scrollbar(self.frame,orient='vertical',command=self.table.yview)
        self.table.config(yscrollcommand=self.bar.set)
        self.table.tag_configure('review',foreground=WARN)
        self.table.tag_configure('alternate',background='#1e1e1e')
        self.table.tag_configure('child',background=BG,foreground=MUTED)
        self.table.bind('<Double-1>', self.double)
        self.table.bind('<Return>',lambda e:self.edit())
        self.table.bind('<Delete>',lambda e:self.discard())
        self.table.bind('<Button-3>',self.row_menu)
        self.table.bind('<<TreeviewSelect>>',self.selection_hint)
        self.refresh()
        self.poll()

    def close(self):
        self.executor.shutdown(wait=False, cancel_futures=True)
        self.uploads.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    def probe_reports(self):
        if not getattr(self,'probing',False):
            self.probing = True
            self.uploads.submit(lambda:self.events.put(('probe',report_probe())))

    def more_menu(self):
        menu = tk.Menu(self.root,tearoff=False,bg=PANEL,fg=INK,activebackground=ACTIVE,activeforeground=INK)
        consent = catalog.DIRECTORY/'share-reports.flag'
        if REPORT_URL and USE_WINHTTP:
            menu.add_command(label='Проверить связь без снимков',command=self.probe_reports)
        if REPORT_URL and consent.exists():
            menu.add_command(label='Отключить отправку отчётов',command=lambda:consent.unlink(missing_ok=True))
        menu.add_command(label='Запомнить предмет',command=lambda:self.capture(True),
                         accelerator=self.keys.mapping['teach'])
        if self.image is not None and not self.reading:
            menu.add_separator()
            menu.add_command(label='Настроить сетку',command=self.grid_dialog)
            menu.add_command(label='Обвести карточку',command=self.manual)
            menu.add_command(label='Сканировать снова',command=self.repeat,
                             accelerator=self.keys.mapping['repeat'])
        if self.table.selection() and not self.reading:
            menu.add_separator()
            menu.add_command(label='Изменить строку',command=self.edit,accelerator='Enter')
            menu.add_command(label='Убрать строку',command=self.discard,accelerator='Del')
        menu.add_separator()
        menu.add_command(label='Горячие клавиши',command=self.shortcuts)
        menu.update_idletasks()
        x = self.more.winfo_rootx()+self.more.winfo_width()-menu.winfo_reqwidth()
        self.popup(menu,x,self.more.winfo_rooty()+self.more.winfo_height())

    def row_menu(self,event):
        ident = self.table.identify_row(event.y)
        if not ident or self.reading:
            return
        self.table.selection_set(ident)
        menu = tk.Menu(self.root,tearoff=False,bg=PANEL,fg=INK,activebackground=ACTIVE,activeforeground=INK)
        menu.add_command(label='Изменить',command=self.edit,accelerator='Enter')
        menu.add_command(label='Убрать из расчёта',command=self.discard,accelerator='Del')
        self.popup(menu,event.x_root,event.y_root)

    def popup(self,menu,x,y):
        previous = getattr(self,'popup_menu',None)
        if previous is not None:
            previous.destroy()
        self.popup_menu = menu
        menu.bind('<Unmap>',lambda event:menu.grab_release() if menu.grab_current()==menu else None)
        menu.tk_popup(x,y)

    def selection_hint(self,event=None):
        selection = self.table.selection()
        if self.reading or not selection:
            return
        ident = selection[0]
        note = self.table.set(ident,'note')
        if ident in self.groups:
            indices = self.groups[ident]
            missing = sum(not self.stacks[i].qty for i in indices)
            if missing:
                hint = 'Раскрой группу и укажи пропущенное количество.'
            elif not self.stacks[indices[0]].name:
                hint = 'Двойной щелчок по группе — название и цена для всех стопок.'
            else:
                hint = 'Стрелка раскрывает стопки. Двойной щелчок по группе меняет цену.'
        else:
            hint = note+'   ·   Дважды нажми на строку, чтобы её изменить.'
        self.message.config(text=hint,fg=MUTED)


    def shortcuts(self):
        win = tk.Toplevel(self.root,bg=PANEL,padx=20,pady=16)
        win.title('Горячие клавиши')
        win.transient(self.root)
        win.grab_set()
        fields = {}
        label(win,'Горячие клавиши',13,ACCENT,True).pack(anchor='w',pady=8)
        for action,title in ACTIONS.items():
            row = tk.Frame(win,bg=PANEL)
            row.pack(fill='x',pady=7)
            caption = label(row,title)
            caption.config(width=26)
            caption.pack(side='left')
            binding = self.keys.mapping[action].split(' + ')
            mods = {}
            for mod in MODS:
                mods[mod] = tk.BooleanVar(value=mod in binding)
                tk.Checkbutton(row,text=mod,variable=mods[mod],bg=PANEL,fg=INK,
                               activebackground=PANEL,activeforeground=INK,selectcolor=BG).pack(side='left')
            field = ttk.Combobox(row,width=10,state='readonly',values=['Выкл.',*KEYS])
            field.set(binding[-1] or 'Выкл.')
            field.pack(side='left')
            fields[action] = (mods,field)
        def apply():
            values = {}
            for action,(mods,field) in fields.items():
                key = field.get()
                modifiers = [m for m,v in mods.items() if v.get()]
                if key == 'Выкл.':
                    values[action] = ''
                    continue
                if not modifiers and len(key)==1:
                    return messagebox.showinfo('Клавиши','Для буквы или цифры добавь Ctrl, Alt или Shift.',parent=win)
                value = ' + '.join(modifiers+[key])
                if value in values.values():
                    return messagebox.showinfo('Клавиши','Выбери разные сочетания для действий.',parent=win)
                values[action] = value
            try:
                self.keys.change(values)
            except OSError as exc:
                return messagebox.showerror('Клавиши',str(exc),parent=win)
            win.destroy()
            self.update_keys()
        button(win,'Сохранить',apply,True).pack(fill='x',pady=10)

    def update_keys(self, missing=()):
        key = self.keys.mapping['capture']
        text = 'Выделить область'
        if key and key not in missing:
            text += '   '+key.replace(' ','')
        self.capture_button.config(text=text)
        if hasattr(self,'table'):
            self.root.update_idletasks()
            self.root.minsize(min(self.root.winfo_screenwidth()-20,max(780,self.capture_button.winfo_reqwidth()+410)),505)
        if missing:
            messagebox.showinfo('Горячие клавиши','Занято или недоступно — '+', '.join(missing)+
                                '. Выбери другое сочетание в «Клавиши».')

    def grid_dialog(self):
        if self.image is None or self.reading:
            return messagebox.showinfo('Сетка','Сначала выдели область или открой снимок.')
        win = tk.Toplevel(self.root,bg=PANEL,padx=15,pady=12)
        win.title('Разделить снимок по клеткам')
        win.transient(self.root)
        win.grab_set()
        row = tk.Frame(win,bg=PANEL)
        row.pack(pady=5)
        image = self.image.copy()
        image.thumbnail((min(850,self.root.winfo_screenwidth()-100),self.root.winfo_screenheight()-250))
        canvas = tk.Canvas(win,width=image.width,height=image.height,highlightthickness=0)
        canvas.pack()
        canvas.photo = ImageTk.PhotoImage(image)
        canvas.create_image(0,0,image=canvas.photo,anchor='nw')
        label(win,'Перетащи линию мышью к границе предметов.',10,ACCENT).pack(pady=5)
        fields = []
        dims = (self.image.width,self.image.height)
        scale = (image.width/dims[0],image.height/dims[1])
        cuts = [list(axis) for axis in self.grid] if self.grid else [[],[]]
        def redraw():
            canvas.delete('grid')
            for n,axis in enumerate(cuts):
                for value in axis[1:-1]:
                    offset = value*scale[n]
                    points = (0,offset,image.width,offset) if n else (offset,0,offset,image.height)
                    canvas.create_line(*points,fill=ACCENT,width=2,tags='grid')

        def reset_axis(n):
            value = fields[n].get()
            if value.isdecimal() and len(value)<=2 and 1<=int(value)<=60:
                count = int(value)
                cuts[n] = [round(i*dims[n]/count) for i in range(count+1)]
            else:
                cuts[n] = []
            redraw()

        drag = []
        def select_line(event):
            drag.clear()
            distances = [(abs(pos*scale[n]-(event.x,event.y)[n]),n,i)
                         for n,axis in enumerate(cuts) for i,pos in enumerate(axis)
                         if 0<i<len(axis)-1]
            if distances and min(distances)[0]<=9:
                _,n,i = min(distances)
                drag.extend((n,i))

        def move_line(event):
            if drag:
                n,i = drag
                axis = cuts[n]
                value = round((event.x,event.y)[n]/scale[n])
                axis[i] = max(axis[i-1]+14,min(value,axis[i+1]-14))
                redraw()
        canvas.bind('<Button-1>',select_line)
        canvas.bind('<B1-Motion>',move_line)
        canvas.bind('<ButtonRelease-1>',lambda e:drag.clear())
        guess = [len(axis)-1 for axis in cuts] if self.grid else (max(1,round(dims[0]/74)),max(1,round(dims[1]/76)))
        for title,default in zip(['Столбцы','Ряды'],guess):
            label(row,title).pack(side='left')
            var = tk.StringVar(value=str(default))
            fields.append(var)
            ttk.Spinbox(row,from_=1,to=60,width=5,textvariable=var).pack(side='left',padx=8)
            index = len(fields)-1
            var.trace_add('write',lambda *_,n=index:reset_axis(n))
            if not self.grid:
                reset_axis(index)
        redraw()
        def apply(auto=False):
            if auto:
                self.grid = None
            else:
                try:
                    cols,rows = (int(f.get()) for f in fields)
                    if not (1<=cols<=60 and 1<=rows<=60 and self.image.width/cols>=14 and self.image.height/rows>=14):
                        raise ValueError
                except ValueError:
                    return messagebox.showinfo('Сетка','Проверь размеры ячеек и число рядов.',parent=win)
                if any(len(axis)!=count+1 or any(b-a<14 for a,b in zip(axis,axis[1:]))
                       for axis,count in zip(cuts,(cols,rows))):
                    return messagebox.showinfo('Сетка','Увеличь ширину или высоту ячеек.',parent=win)
                self.grid = tuple(tuple(axis) for axis in cuts)
            win.destroy()
            self.repeat()
        controls = tk.Frame(win,bg=PANEL)
        controls.pack(pady=10)
        button(controls,'Авто',lambda:apply(True)).pack(side='left',padx=6)
        button(controls,'Разделить и пересчитать',apply,True).pack(side='left')

    def copy_total(self, discount=0):
        try:
            self.root.clipboard_clear()
            self.root.clipboard_append(amount(self.amounts[discount]).replace(' ', ''))
        except tk.TclError:
            messagebox.showerror('PoligonLoot', 'Буфер обмена занят. Попробуйте ещё раз.')
            return
        if self.copy_timer:
            self.root.after_cancel(self.copy_timer)
        self.reset_copy()
        self.copy_buttons[discount].config(text='Скопировано')
        self.copy_timer = self.root.after(1500, self.reset_copy)

    def reset_copy(self):
        self.copy_timer = None
        for copy in self.copy_buttons.values():
            copy.config(text='Копировать')

    def refresh(self):
        prices = catalog.prices()
        expanded = {self.group_members[key] for key in self.groups
                    if self.table.item(key,'open')}
        self.group_members = {}
        self.table.delete(*self.table.get_children())
        self.photos = []
        self.groups = {}
        total = counted = pieces = 0
        groups = group_stacks(self.stacks)
        for i, stack in enumerate(self.stacks):
            if stack.qty and stack.name in prices:
                total += stack.qty*prices[stack.name]
                counted += 1
            pieces += stack.qty or 0
            thumb = stack.image.copy()
            thumb.thumbnail((54,34))
            self.photos.append(ImageTk.PhotoImage(thumb))

        def insert(parent, indices, ident):
            stack = self.stacks[indices[0]]
            unit = prices.get(stack.name)
            qty = sum(self.stacks[i].qty or 0 for i in indices)
            missing = sum(not self.stacks[i].qty for i in indices)
            issues = []
            if not stack.name:
                issues.append('Выбери вариант' if stack.candidates else 'Нужен образец')
            elif unit is None:
                issues.append('Нет цены')
            if missing:
                issues.append('Нет числа' if len(indices)==1 else f'Пропусков {missing}')
            status = ' · '.join(issues) or stack.source
            if len(indices)>1:
                status = f'{len(indices)} стоп.  '+(' · '.join(issues) or '▸ Подробнее')
            cost = amount(qty*unit) if unit is not None and qty else '—'
            title = stack.name or ('Выбрать предмет' if stack.candidates else 'Указать название')
            quantity = str(qty) + (' + ?' if missing else '') if qty else 'Указать'
            values = [title,quantity,amount(unit) if unit is not None else 'Указать',cost,status]
            self.table.insert(parent,'end',iid=ident,image=self.photos[indices[0]],values=values,
                              tags=('review',) if issues else ('child',) if parent else ('alternate',) if row%2 else ())
        for row,group in enumerate(groups):
            parent = ''
            if len(group)>1:
                parent = 'g'+str(group[0])
                self.groups[parent] = group
                insert('',group,parent)
                self.group_members[parent] = tuple(id(self.stacks[i]) for i in group)
                if self.group_members[parent] in expanded:
                    self.table.item(parent,open=True)
            for i in group:
                insert(parent,[i],str(i))
        self.amounts = {}
        for discount, value in self.totals.items():
            cents = (total*(100-discount)+50)//100
            self.amounts[discount] = cents
            value.config(text=amount(cents)+' ₽')
            self.copy_buttons[discount].config(state='normal' if counted else 'disabled', text='Копировать')
        missing = len(self.stacks)-counted
        summary = f'{pieces} шт.   ·   Учтено {counted} из {len(self.stacks)} стопок'
        self.stats.config(text=summary if self.stacks else '',fg=WARN if missing else MUTED)
        if self.stacks:
            self.empty.place_forget()
            self.bar.pack(side='right',fill='y')
            self.table.pack(fill='both',expand=True)
            first = self.table.get_children()[0]
            self.table.selection_set(first)
            self.table.focus(first)
            self.selection_hint()
        else:
            self.table.pack_forget()
            self.bar.pack_forget()
            self.empty.place(relx=.5,rely=.5,anchor='center')
            self.empty_label.config(text='Выдели область инвентаря' if self.image is None else 'Предметы не найдены')
            self.empty_help.config(text='Нажми «Выделить область» или открой скриншот.' if self.image is None else 'Проверь границы ячеек в меню «Ещё → Настроить сетку».')
            self.message.config(text='')

    def quick_price(self, name):
        win = tk.Toplevel(self.root,bg=PANEL,padx=22,pady=14)
        win.title('Цена за штуку')
        win.transient(self.root)
        win.grab_set()
        label(win,name,13,ACCENT,True).pack(anchor='w')
        qty = sum(s.qty or 0 for s in self.stacks if s.name == name)
        label(win,'Цена за штуку, ₽').pack(anchor='w',pady=6)
        cents = catalog.prices().get(name)
        value = tk.StringVar(value=amount(cents) if cents is not None else '')
        entry = ttk.Entry(win,textvariable=value)
        entry.pack(fill='x')
        result = label(win,'',12)
        result.pack(anchor='w',pady=10)
        def preview_price(*_):
            try:
                result.config(text=f'{qty} шт. × {amount(price(value.get()))} ₽ = {amount(qty*price(value.get()))} ₽')
            except ValueError:
                result.config(text='Укажи цену за штуку')
        def save():
            try:
                catalog.save(name,price(value.get()))
            except Exception as exc:
                return messagebox.showerror('Цена',str(exc),parent=win)
            win.destroy()
            self.refresh()
        value.trace_add('write',preview_price)
        preview_price()
        button(win,'Сохранить цену',save,True).pack(fill='x')
        entry.focus_set()
        entry.selection_range(0,'end')
        win.bind('<Return>',lambda e:save())
        win.bind('<Escape>',lambda e:win.destroy())

    def double(self,event):
        ident = self.table.identify_row(event.y)
        if not ident or self.reading:
            return
        self.table.selection_set(ident)
        if 'indicator' in self.table.identify_element(event.x,event.y):
            return 'break'
        if self.table.identify_column(event.x)=='#3':
            stack = self.stacks[self.groups[ident][0] if ident in self.groups else int(ident)]
            if stack.name:
                self.quick_price(stack.name)
                return 'break'
        self.edit()
        return 'break'

    def capture(self, teach=False):
        if self.selecting or self.root.grab_current() or (teach and self.reading):
            return
        self.teaching = teach
        self.selecting = True
        self.root.withdraw()
        self.root.after(220,self.freeze)

    def freeze(self):
        try:
            image,x,y = snapshot()
            rectangle(self.root,image,x,y,self.selected)
        except Exception as exc:
            self.root.deiconify()
            self.selecting = False
            messagebox.showerror('Захват', str(exc))

    def selected(self, image, bounds):
        self.selecting = False
        teach, self.teaching = self.teaching, False
        if image is not None:
            if teach:
                self.analyze(image,teach=True)
            else:
                self.grid = None
                self.image = image
                self.repeat()

    def open_file(self):
        path = filedialog.askopenfilename()
        if path:
            try:
                with Image.open(path) as image:
                    self.selected(image.convert('RGB'),None)
            except Exception as exc:
                messagebox.showerror('Открытие',str(exc))

    def ask_feedback(self):
        # Repeat can rescan the same image before the upload completes.
        if any(review[0] is self.image for review in self.pending_reports.values()):
            self.review = None
            self.yes.pack_forget()
            self.no.pack_forget()
            self.question.config(text='Отправляю…',fg=INK)
            self.feedback.grid()
            return
        rows = []
        for parent in self.table.get_children():
            for ident in (parent, *self.table.get_children(parent)):
                index = int(ident.lstrip('g'))
                values = tuple(str(v) for v in self.table.item(ident,'values'))
                rows.append((self.stacks[index].image, values, ident != parent))
        self.review = (self.image, rows, dict(self.amounts))
        self.question.config(text='Всё верно?', fg=INK)
        self.yes.pack(side='left',padx=6)
        self.no.pack(side='left')
        self.feedback.grid()

    def rate(self, positive):
        review = self.review
        if review is None:
            return
        if not positive and REPORT_URL:
            consent = catalog.DIRECTORY/'share-reports.flag'
            if not consent.exists():
                choice = messagebox.askyesnocancel('Отчёты об ошибках',
                    'Отправлять при нажатии ✗ выделенную область и таблицу с ценами '
                    'через Cloudflare в закрытый GitHub разработчика Mashir0ch? '
                    'На снимке могут быть ники. Будут указаны версия и время.\n\n'
                    'Да — отправлять этот и следующие отчёты. Нет — сохранить этот локально. '
                    'Отмена — пропустить. Отключить можно в меню «Ещё».',parent=self.root)
                if choice is None or self.review is not review:
                    return
                if choice:
                    try:
                        consent.touch()
                    except OSError:
                        pass
            else:
                choice = True
            if choice:
                token = object()
                self.pending_reports[token] = review
                self.yes.pack_forget()
                self.no.pack_forget()
                self.question.config(text='Отправляю…')
                self.review = None
                def upload():
                    error = ''
                    try:
                        result = save_feedback(*review,remote=True)
                    except Exception as exc:
                        result = None
                        error = report_error(exc)
                    self.events.put(('report',(token,result,error)))
                self.uploads.submit(upload)
                return
        if positive:
            self.feedback.grid_remove()
        else:
            try:
                save_feedback(*self.review)
            except Exception as exc:
                messagebox.showerror('Не удалось сохранить снимки',str(exc),parent=self.root)
                return
            self.yes.pack_forget()
            self.no.pack_forget()
            self.question.config(text='Сохранено в «Скрины»',fg=ACCENT)
        self.review = None

    def finish_report(self, token, number, error):
        review = self.pending_reports.pop(token,None)
        if review is None:
            return
        status = f'Отчёт #{number}' if number else 'Нет подтверждения'
        if not number and messagebox.askyesno('Отчёт',error+'\n\nПовторной отправки не будет. '
                'Сохранить обе картинки в «Скрины»?',parent=self.root):
            while True:
                try:
                    save_feedback(*review)
                    status = 'Сохранено в «Скрины»'
                    break
                except Exception as exc:
                    if not messagebox.askretrycancel('Не удалось сохранить снимки',str(exc),parent=self.root):
                        status = 'Не сохранено'
                        break
        if review[0] is self.image and self.question['text']=='Отправляю…':
            self.question.config(text=status)

    def repeat(self):
        if self.image is not None:
            self.stacks.clear()
            self.refresh()
            self.analyze(self.image)

    def analyze(self, image, bounds=None, teach=False):
        self.version += 1
        version = self.version
        grid = self.grid
        try:
            prices, samples = catalog.saved_names(), catalog.samples()
        except catalog.sqlite3.Error as exc:
            self.reading = False
            messagebox.showerror('Мои предметы',str(exc),parent=self.root)
            return
        if not teach:
            self.feedback.grid_remove()
            self.review = None
        self.reading = True
        if not self.stacks:
            self.empty_label.config(text='Распознаю предметы…')
            self.empty_help.config(text='')
        else:
            self.message.config(text='Распознаю предметы…')
        def worker():
            try:
                values = scan(image, prices, samples, single=teach or bounds is not None,grid=grid)
                self.events.put(('done',(version,values,bounds,teach)))
            except Exception as exc:
                self.events.put(('error',(version,str(exc))))
        if self.pending:
            self.pending.cancel()
        self.pending = self.executor.submit(worker)

    def poll(self):
        try:
            while not self.events.empty():
                kind,data = self.events.get()
                if kind in ACTIONS:
                    if not self.root.grab_current() and not self.selecting:
                        if kind == 'repeat':
                            self.repeat()
                        else:
                            self.capture(kind == 'teach')
                elif kind == 'probe':
                    self.probing = False
                    messagebox.showinfo('Связь с сервером отчётов',data,parent=self.root)
                elif kind == 'report':
                    self.finish_report(*data)
                elif kind == 'keys':
                    self.update_keys(data)
                elif data[0] == self.version:
                    self.reading = False
                    if kind == 'error':
                        self.refresh()
                        self.message.config(text=data[1],fg=WARN)
                        continue
                    _, values, bounds, teach = data
                    if (teach or bounds) and not values:
                        self.refresh()
                        self.message.config(text='В выделении нет предмета.',fg=WARN)
                        continue
                    if teach:
                        self.refresh()
                        self.editor(self.root, values[0], teaching=True)
                        continue
                    if bounds:
                        l,t,r,b = bounds
                        values[0].box = (l,t,r-l,b-t)
                        self.stacks = [s for s in self.stacks if not overlaps(s.box,values[0].box)]
                    self.stacks.extend(values)
                    self.refresh()
                    self.ask_feedback()
                    if bounds:
                        ident = str(len(self.stacks)-1)
                        self.table.see(ident)
                        self.table.selection_set(ident)
                        self.edit()
        finally:
            self.root.after(45 if self.reading else 90,self.poll)

    def manual(self):
        if self.image is not None and not self.reading:
            def add(crop, bounds):
                if crop is not None:
                    self.analyze(crop,bounds)
            rectangle(self.root,self.image,0,0,add,False)

    def discard(self):
        if self.table.selection() and not self.reading:
            ident = self.table.selection()[0]
            if ident in self.groups:
                if not messagebox.askyesno('Удалить группу','Убрать все стопки этой группы из расчёта?'):
                    return
                for index in reversed(self.groups[ident]):
                    self.stacks.pop(index)
            else:
                self.stacks.pop(int(ident))
            self.refresh()

    def edit(self):
        if self.table.selection() and not self.reading:
            ident = self.table.selection()[0]
            if ident in self.groups:
                members = [self.stacks[i] for i in self.groups[ident]]
                if members[0].name:
                    self.quick_price(members[0].name)
                else:
                    self.editor(self.root, members[0], members=members)
            else:
                self.editor(self.root, self.stacks[int(ident)])

    def editor(self, parent, stack=None, original='', after=None, teaching=False, members=None):
        win = tk.Toplevel(parent,bg=PANEL,padx=22,pady=15)
        win.title('Карточка предмета')
        win.transient(parent)
        win.grab_set()
        prices = catalog.prices()
        current = stack.name if stack else original
        if stack:
            preview(win,stack.image,(300,155)).pack(pady=5)
        label(win,'Название предмета',11,INK,True).pack(anchor='w')
        name = tk.StringVar(value=current)
        cost = tk.StringVar(value=amount(prices[current]) if current in prices else '')
        saved = catalog.saved_names()
        suggestions = list(stack.candidates) if stack else []
        names = suggestions + [n for n in saved if n not in suggestions]
        names += sorted(set(NAMES)-set(names))
        def choices():
            term = norm(name.get()) if name.get() not in names else ''
            field['values'] = [n for n in names if term in norm(n)]
        field = ttk.Combobox(win,textvariable=name,width=38,postcommand=choices)
        field.pack(fill='x',pady=6,ipady=4)
        auto_cost = cost.get()
        def fill(*_):
            nonlocal auto_cost
            value = name.get().strip()
            if value in saved or (stack and cost.get() == auto_cost):
                auto_cost = amount(prices[value]) if value in prices else ''
                cost.set(auto_cost)
        name.trace_add('write',fill)
        if suggestions:
            label(win,'Похожие иконки  ·  выбери название или введи своё',9,WARN).pack(anchor='w')
            options = ttk.Combobox(win,values=suggestions,state='readonly',width=38)
            options.set('Показать варианты')
            options.pack(fill='x',pady=5)
            options.bind('<<ComboboxSelected>>',lambda event:name.set(options.get()))
        label(win,'Цена за штуку, ₽  ·  необязательно').pack(anchor='w')
        entry = ttk.Entry(win,textvariable=cost)
        entry.pack(fill='x',pady=6)
        learn = tk.BooleanVar(value=True)
        if stack:
            if members:
                pieces = sum(member.qty or 0 for member in members)
                label(win,f'Для всей группы · {len(members)} стопок · {pieces} шт.',11,ACCENT,True).pack(anchor='w',pady=6)
                label(win,'Число в отдельной стопке можно исправить, раскрыв группу.',9,MUTED).pack(anchor='w')
            else:
                label(win,'Количество на образце' if teaching else 'Количество в этой стопке').pack(anchor='w')
                qty = ttk.Entry(win)
                qty.insert(0,str(stack.qty or ''))
                qty.pack(fill='x',pady=6)
            tk.Checkbutton(win,text='Запомнить вид карточки',variable=learn,bg=PANEL,fg=INK,
                           selectcolor=BG,activebackground=PANEL,activeforeground=INK).pack(anchor='w',pady=5)
        def close():
            win.destroy()
            if parent != self.root:
                parent.grab_set()
        def save():
            title = name.get().strip()
            try:
                if not title:
                    raise ValueError('Введи название.')
                cents = price(cost.get()) if cost.get().strip() else None
                if original and title != original and title in saved:
                    raise ValueError('Такой предмет уже есть в списке.')
                if stack and not members:
                    raw = qty.get().strip()
                    if raw and (not raw.isdecimal() or len(raw)>8 or int(raw)<1):
                        raise ValueError('Количество должно быть целым числом от 1 до 99999999.')
                if stack and cents is None:
                    cents = prices.get(title)
                images = [m.image for m in (members or [stack])] if stack and learn.get() else []
                catalog.save(title,cents,images,original)
            except Exception as exc:
                return messagebox.showerror('Карточка',str(exc),parent=win)
            if stack:
                if not members:
                    stack.qty = int(raw) if raw else None
                for member in members or [stack]:
                    member.name = title
                    member.source = 'Подтверждено'
                    member.candidates = ()
            if original:
                for other in self.stacks:
                    if other.name == original:
                        other.name = title
            if stack and learn.get():
                samples = catalog.samples()
                for other in self.stacks:
                    if not other.name and similar(np.asarray(other.image),samples) == title:
                        other.name,other.source = title,'Мой образец'
                        other.candidates = ()
            close()
            self.refresh()
            if after:
                after()
        button(win,'Сохранить для всей группы' if members else 'Сохранить предмет',save,True).pack(fill='x',pady=10)
        win.bind('<Return>',lambda e:save())
        win.bind('<Escape>',lambda e:close())
        win.protocol('WM_DELETE_WINDOW',close)
        focus = entry if current else field
        focus.focus_set()
        focus.selection_range(0,'end')

    def library(self):
        win = tk.Toplevel(self.root,bg=BG,padx=15,pady=15)
        win.title('Мои предметы')
        win.transient(self.root)
        win.grab_set()
        label(win,'Мои предметы',16,ACCENT,True).pack(anchor='w',pady=6)
        search = ttk.Entry(win)
        search.pack(fill='x',pady=6)
        table = ttk.Treeview(win,columns=('name','price','samples'),show='headings',selectmode='browse')
        for key,title,width in [('name','Название',275),('price','Цена, ₽',150),('samples','Образцы',120)]:
            table.heading(key,text=title)
            table.column(key,width=width)
        table.config(height=7)
        table.pack(fill='both',expand=True)
        def refresh(*_):
            table.delete(*table.get_children())
            priced = catalog.prices()
            for name,cents,n in catalog.db.execute('SELECT items.name,cents,count(image) FROM items LEFT JOIN samples USING(name) GROUP BY items.name ORDER BY items.name'):
                if term.get().casefold() in name.casefold():
                    table.insert('','end',values=(name,amount(cents) if name in priced else 'Нет цены',n))
        def selected():
            if table.selection():
                return table.set(table.selection()[0],'name')
        def change():
            if selected():
                self.editor(win,original=selected(),after=refresh)
        def remove(samples=False):
            name = selected()
            if not name:
                return
            prompt = 'Стереть образцы' if samples else 'Удалить предмет и все его образцы'
            if messagebox.askyesno('Подтверждение',f'{prompt} «{name}»?',parent=win):
                catalog.remove(name,samples)
                refresh()
                self.refresh()
        term = tk.StringVar()
        refresh()
        search.configure(textvariable=term)
        term.trace_add('write', refresh)
        search.focus_set()
        table.bind('<Double-1>',lambda e:change())
        controls = tk.Frame(win,bg=BG)
        controls.pack(pady=8)
        button(controls,'Добавить',lambda:self.editor(win,after=refresh),True).pack(side='left')
        button(controls,'Изменить',change).pack(side='left',padx=5)
        button(controls,'Стереть образцы',lambda:remove(True)).pack(side='left')
        button(controls,'Удалить',remove).pack(side='left',padx=5)
        win.bind('<Escape>',lambda e:win.destroy())


def run():
    root = tk.Tk()
    App(root)
    root.mainloop()
