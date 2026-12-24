import ctypes
import io
import json
import os
from pathlib import Path
import wave
from ctypes import wintypes
import sys
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from decimal import Decimal, InvalidOperation
from PIL import Image, ImageGrab, ImageTk
import numpy as np
from recognition import group_stacks, scan, similar, NAMES, norm, overlaps
import catalog

BG = '#10171e'
PANEL = '#19242f'
INK = '#f1f5f8'
MUTED = '#9bafbf'
MINT = '#78e5c1'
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
    return tk.Button(parent, text=text, command=command, font=(FONT, 10, 'bold'),
                     bg=MINT if primary else '#2a3a49', fg=BG if primary else INK,
                     relief='flat', bd=0, padx=14, pady=9, cursor='hand2',
                     activebackground='#abeedc', activeforeground=BG)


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
        canvas.create_rectangle(18,18,415,56,fill=BG,outline=MINT,tags='hint')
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
            canvas.create_rectangle(*start, e.x, e.y, outline=MINT, width=2, tags='box')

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


def save_feedback(original, rows, totals):
    from datetime import datetime
    from pathlib import Path
    from PIL import ImageDraw, ImageFont
    import tempfile
    import os

    folder = Path(__file__).resolve().parent/'Скрины'
    folder.mkdir(exist_ok=True)
    font_path = (str(Path(os.environ.get('WINDIR', 'C:/Windows'))/'Fonts/segoeui.ttf')
                 if sys.platform == 'win32' else 'DejaVuSans.ttf')
    font = ImageFont.truetype(font_path,18)
    small = ImageFont.truetype(font_path,14)
    stamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S_%f')
    report = Image.new('RGB',(1120,240+max(1,len(rows))*68),BG)
    draw = ImageDraw.Draw(report)
    draw.text((22,15),'Loot Lens 2.20   /   '+stamp,font=font,fill=MINT)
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
                  font=font,fill=INK if discount else MINT,anchor='rt')
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        path = Path(temp)
        original.save(path/'1-Выделение.png')
        report.save(path/'2-Результат.png')
        path.rename(folder/stamp)


def play_timer_sound(volume):
    if not volume or sys.platform != 'win32':
        return
    import winsound

    media = Path(os.environ.get('WINDIR', r'C:\Windows')) / 'Media'
    for filename in ('Windows Notify System Generic.wav', 'Windows Ding.wav'):
        try:
            with wave.open(str(media / filename), 'rb') as source:
                params = source.getparams()
                if params.sampwidth not in (1, 2):
                    continue
                frames = source.readframes(params.nframes)
        except (OSError, EOFError, wave.Error):
            continue
        dtype, centre = ('u1', 128) if params.sampwidth == 1 else ('<i2', 0)
        samples = np.frombuffer(frames, dtype=dtype).astype(np.float32)
        adjusted = np.rint((samples - centre) * volume / 100 + centre).astype(dtype)
        output = io.BytesIO()
        with wave.open(output, 'wb') as sound:
            sound.setparams(params)
            sound.writeframes(adjusted.tobytes())
        winsound.PlaySound(output.getvalue(), winsound.SND_MEMORY | winsound.SND_NODEFAULT)
        return
    raise OSError('Системный звук Windows не найден.')


class App:
    def __init__(self, root):
        self.root = root
        self.events = queue.Queue()
        self.keys = Shortcuts(self.events)
        self.grid = None
        self.teaching = False
        self.stacks = []
        self.image = None
        self.selecting = False
        self.version = 0
        self.reading = False
        root.title('Loot Lens 2.20')
        root.configure(bg=BG)
        root.option_add('*Font', (FONT,10))
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('Treeview', background=PANEL, fieldbackground=PANEL,
                        foreground=INK, rowheight=58, font=(FONT,11), borderwidth=0)
        style.map('Treeview', background=[('selected','#284958')],foreground=[('selected',INK)])
        style.configure('Treeview.Heading', background='#22313f', foreground=MUTED,
                        font=(FONT,10), padding=8, relief='flat')
        style.map('Treeview.Heading',background=[('active','#22313f')])
        style.configure('TEntry', fieldbackground='#fff',foreground=BG, padding=6)
        top = tk.Frame(root,bg=BG)
        top.pack(fill='x', padx=16, pady=14)
        self.capture_button = button(top,'Выделить область',self.capture,True)
        self.capture_button.pack(side='left')
        button(top,'Открыть файл',self.open_file).pack(side='left',padx=8)
        self.more = button(top,'Ещё ▾',self.more_menu)
        self.more.pack(side='right')
        button(top,'Мои предметы',self.library).pack(side='right',padx=8)
        self.update_keys()
        top.update_idletasks()
        minimum = min(root.winfo_screenwidth()-20,max(720,top.winfo_reqwidth()+55))
        root.minsize(minimum,435)
        root.geometry(f'{max(minimum, min(830,root.winfo_screenwidth()-20))}x615')
        summary = tk.Frame(root,bg=BG)
        summary.pack(side='bottom',fill='x',padx=18,pady=14)
        summary.columnconfigure(0, weight=1)
        self.stats = label(summary,'',10,MUTED)
        self.stats.grid(row=0,column=0,sticky='w')
        self.review = None
        self.feedback = tk.Frame(summary,bg=BG)
        self.feedback.grid(row=1,column=0,rowspan=2,sticky='w')
        self.question = label(self.feedback,'Всё верно?',11)
        self.question.pack(side='left')
        self.yes = button(self.feedback,'✓',lambda:self.rate(True))
        self.no = button(self.feedback,'✗',lambda:self.rate(False))
        for control, color in ((self.yes,MINT),(self.no,'#ff8383')):
            control.config(fg=color,font=('Segoe UI Symbol' if sys.platform=='win32' else FONT,14))
        self.feedback.grid_remove()
        self.totals = {}
        self.copy_buttons = {}
        self.copy_timer = None
        for row, discount in enumerate((0, 2, 5)):
            title = f'−{discount}%' if discount else 'Итого'
            label(summary,title,11,INK).grid(row=row,column=1,sticky='e',padx=10)
            value = label(summary,'0 ₽',14 if discount else 20,INK if discount else MINT,True)
            value.grid(row=row,column=2,sticky='e')
            copy = button(summary,'Копировать',lambda d=discount:self.copy_total(d))
            copy.config(width=12)
            copy.grid(row=row,column=3,padx=(10,0),pady=2)
            self.totals[discount] = value
            self.copy_buttons[discount] = copy
        self.total = self.totals[0]
        self.copy_button = self.copy_buttons[0]
        self.message = label(root,'',10,MUTED)
        self.message.bind('<Configure>',lambda e:self.message.config(wraplength=max(200,e.width-8)))
        self.message.pack(side='bottom',fill='x',padx=18,pady=(9,0))
        self.frame = tk.Frame(root,bg=PANEL)
        self.frame.pack(fill='both',expand=True,padx=16)
        self.empty = tk.Frame(self.frame,bg=PANEL)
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
        self.table.bind('<Double-1>', self.double)
        self.table.bind('<Return>',lambda e:self.edit())
        self.table.bind('<Delete>',lambda e:self.discard())
        self.table.bind('<Button-3>',self.row_menu)
        self.table.bind('<<TreeviewSelect>>',self.selection_hint)
        self.refresh()
        self.timer_file = catalog.DIRECTORY / 'timer.json'
        self.timer = (False, 300, 70)
        try:
            enabled, seconds, volume = json.loads(self.timer_file.read_text(encoding='utf-8'))
            if (type(enabled) is bool and type(seconds) is int and 1 <= seconds <= 86400
                    and type(volume) is int and 0 <= volume <= 100):
                self.timer = (enabled, seconds, volume)
        except (OSError, ValueError, TypeError):
            pass
        self.timer_job = None
        self.schedule_timer()
        self.poll()

    def schedule_timer(self):
        if self.timer_job is not None:
            self.root.after_cancel(self.timer_job)
        self.timer_job = None
        enabled, seconds, _ = self.timer
        if enabled:
            self.timer_job = self.root.after(seconds * 1000, self.timer_tick)

    def timer_tick(self):
        self.timer_job = None
        self.play_reminder(self.timer[2])
        self.schedule_timer()

    def play_reminder(self, volume):
        def play():
            try:
                play_timer_sound(volume)
            except (OSError, RuntimeError) as error:
                self.events.put(('timer_error', str(error)))
        threading.Thread(target=play, daemon=True).start()

    def timer_settings(self):
        window = tk.Toplevel(self.root)
        window.title('Таймер')
        window.transient(self.root)
        window.grab_set()
        body = ttk.Frame(window, padding=16)
        body.pack(fill='both', expand=True)
        enabled, seconds, volume = self.timer
        active = tk.BooleanVar(window, value=enabled)
        interval = tk.StringVar(window, value=str(seconds))
        level = tk.IntVar(window, value=volume)
        ttk.Checkbutton(body, text='Включить звуковой таймер', variable=active).pack(anchor='w')
        ttk.Label(body, text='Интервал в секундах').pack(anchor='w', pady=(12, 0))
        ttk.Spinbox(body, from_=1, to=86400, textvariable=interval).pack(fill='x')
        ttk.Label(body, text='Громкость, %').pack(anchor='w', pady=(12, 0))
        tk.Scale(body, from_=0, to=100, orient='horizontal', variable=level,
                 highlightthickness=0).pack(fill='x')
        ttk.Button(body, text='Проверить звук',
                   command=lambda: self.play_reminder(level.get())).pack(fill='x', pady=(8, 0))

        def save():
            try:
                value = int(interval.get())
                if not 1 <= value <= 86400:
                    raise ValueError
            except ValueError:
                messagebox.showerror('Таймер', 'Укажи интервал от 1 до 86400 секунд.', parent=window)
                return
            settings = (active.get(), value, level.get())
            try:
                temp = self.timer_file.with_suffix('.tmp')
                temp.write_text(json.dumps(settings), encoding='utf-8')
                temp.replace(self.timer_file)
            except OSError as error:
                messagebox.showerror('Таймер', str(error), parent=window)
                return
            self.timer = settings
            self.schedule_timer()
            window.destroy()

        ttk.Button(body, text='Сохранить', command=save).pack(fill='x', pady=(8, 0))

    def more_menu(self):
        menu = tk.Menu(self.root,tearoff=False)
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
        menu.add_command(label='Таймер',command=self.timer_settings)
        menu.add_command(label='Горячие клавиши',command=self.shortcuts)
        menu.update_idletasks()
        x = self.more.winfo_rootx()+self.more.winfo_width()-menu.winfo_reqwidth()
        self.popup(menu,x,self.more.winfo_rooty()+self.more.winfo_height())

    def row_menu(self,event):
        ident = self.table.identify_row(event.y)
        if not ident or self.reading:
            return
        self.table.selection_set(ident)
        menu = tk.Menu(self.root,tearoff=False)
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
        label(win,'Горячие клавиши',13,MINT,True).pack(anchor='w',pady=8)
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
            self.root.minsize(min(self.root.winfo_screenwidth()-20,max(720,self.capture_button.master.winfo_reqwidth()+55)),365)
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
        label(win,'Перетащи линию мышью к границе предметов.',10,MINT).pack(pady=5)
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
                    canvas.create_line(*points,fill=MINT,width=2,tags='grid')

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
            messagebox.showerror('Loot Lens', 'Буфер обмена занят. Попробуйте ещё раз.')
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
            thumb.thumbnail((68,48))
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
                              tags=('review',) if issues else ())
        for group in groups:
            parent = ''
            if len(group)>1:
                parent = 'g'+str(group[0])
                self.groups[parent] = group
                insert('',group,parent)
            for i in group:
                insert(parent,[i],str(i))
        self.amounts = {}
        for discount, value in self.totals.items():
            cents = (total*(100-discount)+50)//100
            self.amounts[discount] = cents
            value.config(text=amount(cents)+' ₽')
            self.copy_buttons[discount].config(state='normal' if counted else 'disabled', text='Копировать')
        missing = len(self.stacks)-counted
        summary = f'{pieces} шт.   ·   Стопок в расчёте {counted} из {len(self.stacks)}'
        self.stats.config(text=summary if self.stacks else '',fg=WARN if missing else MUTED)
        if self.stacks:
            self.empty.place_forget()
            self.bar.pack(side='right',fill='y')
            self.table.pack(fill='both',expand=True)
            self.table.selection_set(self.table.get_children()[0])
            self.selection_hint()
        else:
            self.table.pack_forget()
            self.bar.pack_forget()
            self.empty.place(relx=.5,rely=.5,anchor='center')
            self.empty_label.config(text='Выдели инвентарь на экране' if self.image is None else 'Предметы не найдены')
            self.empty_help.config(text='Или открой готовый скриншот.' if self.image is None else 'Проверь границы ячеек в меню «Ещё → Настроить сетку».')
            self.message.config(text='')

    def quick_price(self, name):
        win = tk.Toplevel(self.root,bg=PANEL,padx=22,pady=14)
        win.title('Цена за штуку')
        win.transient(self.root)
        win.grab_set()
        label(win,name,13,MINT,True).pack(anchor='w')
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
                catalog.save(name,price(value.get()),[s.image for s in self.stacks if s.name == name])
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
        if self.selecting or self.root.grab_current():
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
        if self.review is None:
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
            self.question.config(text='Сохранено в «Скрины»',fg=MINT)
        self.review = None

    def repeat(self):
        if self.image is not None:
            self.stacks.clear()
            self.refresh()
            self.analyze(self.image)

    def analyze(self, image, bounds=None, teach=False):
        self.version += 1
        version = self.version
        grid = self.grid
        prices, samples = catalog.saved_names(), catalog.samples()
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
        threading.Thread(target=worker,daemon=True).start()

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
                elif kind == 'timer_error':
                    self.message.config(text=data,fg=WARN)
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
            self.root.after(90,self.poll)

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
        def fill(*_):
            value = name.get().strip()
            if value in prices:
                cost.set(amount(prices[value]))
            elif value in saved or (stack and current in prices and cost.get() == amount(prices[current])):
                cost.set('')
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
                label(win,f'Для всей группы · {len(members)} стопок · {pieces} шт.',11,MINT,True).pack(anchor='w',pady=6)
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
        label(win,'Мои предметы',16,MINT,True).pack(anchor='w',pady=6)
        search = ttk.Entry(win)
        search.pack(fill='x',pady=6)
        table = ttk.Treeview(win,columns=('name','price','samples'),show='headings',selectmode='browse')
        for key,title,width in [('name','Название',275),('price','Цена, ₽',150),('samples','Образцы',120)]:
            table.heading(key,text=title)
            table.column(key,width=width)
        table.pack(fill='both',expand=True)
        def refresh(*_):
            table.delete(*table.get_children())
            priced = catalog.prices()
            for name,cents,n in catalog.db.execute('SELECT items.name,cents,count(image) FROM items LEFT JOIN samples USING(name) GROUP BY items.name ORDER BY items.name'):
                if search.get().casefold() in name.casefold():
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
        refresh()
        search.bind('<KeyRelease>',refresh)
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
