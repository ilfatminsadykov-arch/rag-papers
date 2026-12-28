"""Экономический расчёт (раздел 5 методички). Создаёт economics/economics.xlsx: все итоги — формулы Excel."""
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter as L
F='Arial'; BLUE=Font(name=F,size=10,color='0000FF'); BLK=Font(name=F,size=10); GRN=Font(name=F,size=10,color='008000')
B=Font(name=F,size=10,bold=True); H=Font(name=F,size=14,bold=True); W=Font(name=F,size=10,bold=True,color='FFFFFF'); G=Font(name=F,size=9,color='555555')
HD=PatternFill('solid',fgColor='143D33'); SEC=PatternFill('solid',fgColor='E2EBE6'); YEL=PatternFill('solid',fgColor='FFFF00')
LINE=Border(bottom=Side(style='thin',color='D0D7D4')); WR=Alignment(wrap_text=True,vertical='top')
wb=Workbook(); R0='#,##0;(#,##0);-'; R4='#,##0.0000;(#,##0.0000);-'; R2='#,##0.00;(#,##0.00);-'
def sheet(name,widths,title,note):
    s=wb.create_sheet(name); s.sheet_view.showGridLines=False
    for i,w in enumerate(widths,1): s.column_dimensions[L(i)].width=w
    s['A1']=title; s['A1'].font=H; s['A2']=note; s['A2'].font=G; return s
def head(s,r,vals):
    for i,v in enumerate(vals,1):
        c=s.cell(r,i,v); c.font=W; c.fill=HD; c.alignment=Alignment(wrap_text=True,vertical='center')
def put(s,r,c,v,fmt=None,font=BLK,fill=None):
    x=s.cell(r,c,v); x.font=font; x.border=LINE; x.alignment=WR
    if fmt: x.number_format=fmt
    if fill: x.fill=fill
    return x
wb.remove(wb.active)
# ---------- 1. исходные данные ----------
s=sheet('Исходные данные',[46,14,14,86],'Исходные данные','Синий текст: вводимые числа. Жёлтая заливка: допущения, которые нужно заменить своими. Остальные листы пересчитываются сами.')
head(s,4,['Параметр','Значение','Единица','Источник или обоснование'])
N={}; r=5
def sec(t):
    global r
    for c in range(1,5): s.cell(r,c).fill=SEC
    s.cell(r,1,t).font=B; r+=1
def inp(key,name,v,unit,src,fmt='General',ass=False):
    global r
    put(s,r,1,name); f=isinstance(v,str) and v.startswith('=')
    put(s,r,2,v,fmt,BLK if f else BLUE,YEL if ass else None); put(s,r,3,unit); put(s,r,4,src,font=G)
    N[key]=f"$B${r}"; r+=1
D='24.12.2026'; A='Допущение. '
sec('Нагрузка')
inp('Q','Запросов в год',20000,'шт.',A+'Отдел или кафедра: 80 вопросов в рабочий день, 250 дней','#,##0',True)
inp('hours','Часов работы сервиса в год',2000,'ч',A+'8 ч × 250 рабочих дней, одинаково для всех вариантов','#,##0',True)
sec('Замеры на ноутбуке')
inp('tin','Токенов на входе LLM',1445,'на запрос','Среднее по 5 запросам: reports/llm_bench_qwen3.5_4b_ctx4.csv','#,##0')
inp('tout','Токенов в ответе LLM',175,'на запрос','Там же. Подсчёт токенизатором Qwen, у других моделей число немного отличается','#,##0')
inp('tllm','Время ответа Qwen3.5 4B',48.8,'с','Там же, среднее','0.0')
inp('ttrain','Время дообучения реранкера',71,'мин','Журнал обучения, 2 эпохи')
sec('Оборудование и электричество')
inp('lap','Ноутбук: Core i5, 16 ГБ, SSD 512 ГБ',63790,'руб.',f'Regard, {D}: OSiO F160I (i5-1235U), близкий аналог. ЗАМЕНИТЬ на цену своего ноутбука: regard.ru/reciept/4923/noutbuki-na-core-i5','#,##0',True)
inp('life','Срок службы',3,'лет','Методичка, раздел 5.3')
inp('maint','Обслуживание и ремонт',0.08,'от CAPEX','Методичка: 5–15 %; 8 %, как в её примере','0.0%')
inp('pidle','Мощность без нагрузки',15,'Вт',A+'Типично для ноутбука','0',True)
inp('pload','Мощность, когда LLM пишет ответ',60,'Вт',A+'Не измерялась','0',True)
inp('tar','Тариф на электричество',6.47,'руб./кВт·ч','Татарстан, дом с газовой плитой: «Вечерняя Казань», evening-kazan.ru (по выдаче поиска, сверить с квитанцией)','0.00',True)
sec('Облачный сервер')
inp('vcpu','vCPU 100 %, Intel Ice Lake',1.24,'руб./ч',f'Yandex Cloud, примеры расчёта с НДС, {D}: yandex.cloud/ru/docs/compute/pricing','0.00')
inp('ram','Память',0.33,'руб./ГБ·ч','Там же. Диск и трафик не учтены','0.00')
inp('c1','Сервер без LLM: vCPU',2,'шт.',A+'Поиск и реранкер работают на процессоре',ass=True)
inp('m1','Сервер без LLM: память',8,'ГБ',A+'e5, ChromaDB, реранкер',ass=True)
inp('c2','Сервер с Qwen3.5 4B: vCPU',8,'шт.',A+'Скорость LLM принята как на ноутбуке',ass=True)
inp('m2','Сервер с Qwen3.5 4B: память',16,'ГБ',A,ass=True)
sec('Сопровождение')
inp('fte','Доля ставки специалиста',0.05,'ставки',A+'Около 8 ч в месяц','0.00',True)
inp('sal','Оклад специалиста',100000,'руб./мес.',A+'Сценарное значение','#,##0',True)
inp('soc','Страховые взносы',0.302,'от оклада','Методичка, раздел 5.3','0.0%')
inp('misc','Интернет и резервные копии',6000,'руб./год',A+'500 руб. в месяц','#,##0',True)
sec('Курс и эффект')
inp('usd','Курс доллара',82.3316,'руб.',f'ЦБ РФ на {D}: tass.ru/ekonomika/28447919','0.0000')
inp('min','Экономия времени на один вопрос',5,'мин',A+'По сравнению с ручным поиском. Не измерялась',ass=True)
inp('ok','Доля полностью верных ответов',0.867,'','Проверка 30 ответов (26 из 30): reports/answers_check.csv','0.0%')
s.freeze_panes='A5'
I=lambda k:f"'Исходные данные'!{N[k]}"
# ---------- 2. цены API ----------
a=sheet('Цены API',[30,14,14,16,20,18,44],'Сколько стоит один ответ LLM через API','Цена = токены входа × цена входа + токены ответа × цена ответа. Поиск и реранкер остаются своими, API заменяет только Qwen.')
head(a,4,['Модель','Вход, за 1 млн токенов','Ответ, за 1 млн токенов','Руб. за 1 запрос','Руб. за 1000 запросов','Руб. в год','Источник'])
O=f'developers.openai.com/api/docs/pricing, {D}'
rows=[('OpenAI GPT-6 Luna',.10,.50,O+'. Самая дешёвая'),('OpenAI GPT-4o mini',.15,.60,O+'. Старая модель'),('OpenAI GPT-5.6 Luna',.20,1.20,O),('OpenAI GPT-5.4 nano',.20,1.25,O),('OpenAI GPT-4.1 mini',.40,1.60,O+'. Старая модель'),('OpenAI GPT-5.4 mini',.75,4.5,O),('OpenAI GPT-6.3 Astra',8,40,O+'. Флагман')]
for i,(n,x,y,src) in enumerate(rows,5):
    put(a,i,1,n); put(a,i,2,x,'"$"0.00',BLUE); put(a,i,3,y,'"$"0.00',BLUE)
    put(a,i,4,f"=({I('tin')}*B{i}+{I('tout')}*C{i})/1000000*{I('usd')}",R4,GRN)
    put(a,i,7,src,font=G)
YA='aistudio.yandex.ru/docs/ru/ai-studio/pricing, '+D+'; рубли с НДС, синхронный режим'
for i,(n,x,y) in enumerate([('Alice AI LLM Flash (Яндекс)',100,200),('YandexGPT Pro 5.1',800,800)],12):
    put(a,i,1,n); put(a,i,2,x,'0 "руб."',BLUE); put(a,i,3,y,'0 "руб."',BLUE)
    put(a,i,4,f"=({I('tin')}*B{i}+{I('tout')}*C{i})/1000000",R4,GRN); put(a,i,7,YA,font=G)
put(a,14,1,'Своя Qwen3.5 4B, только электричество'); put(a,14,2,None); put(a,14,3,None)
put(a,14,4,f"={I('tllm')}*{I('pload')}/3600000*{I('tar')}",R4,GRN); put(a,14,7,'Время ответа × мощность × тариф',font=G)
for i in range(5,15): put(a,i,5,f'=D{i}*1000',R2); put(a,i,6,f"=D{i}*{I('Q')}",R0,GRN)
a['A16']='Цены OpenAI взяты без налогов и комиссии посредника. Рассуждения модели, если их не отключить, оплачиваются как токены ответа.'; a['A16'].font=G
a['A17']='Россия не входит в список стран, где доступен OpenAI API: help.openai.com/en/articles/5347006'; a['A17'].font=G
P=lambda row:f"'Цены API'!$D${row}"
# ---------- 3. варианты ----------
v=sheet('Варианты',[42,20,20,20,20,20],'CAPEX, OPEX, TCO и себестоимость запроса','Рублей в год, если не указано другое. Сопровождение и интернет одинаковы во всех вариантах.')
head(v,4,['Статья','1. Ноутбук + Qwen (сейчас)','2. Ноутбук + OpenAI Luna','3. Облако + OpenAI Luna','4. Облако + Alice AI Flash','5. Облако + Qwen']); v.row_dimensions[4].height=32
vm=lambda c,m:f"={I('hours')}*({I(c)}*{I('vcpu')}+{I(m)}*{I('ram')})"
idle=f"{I('pidle')}*{I('hours')}/1000*{I('tar')}"; extra=f"({I('pload')}-{I('pidle')})*{I('tllm')}*{I('Q')}/3600000*{I('tar')}"
T=[('CAPEX: ноутбук, руб. разово',[f"={I('lap')}"]*2+[0]*3),
('Амортизация',[f"={c}5/{I('life')}" for c in 'BCDEF']),
('Электричество',[f"={idle}+{extra}",f"={idle}",0,0,0]),
('Обслуживание и ремонт',[f"={c}5*{I('maint')}" for c in 'BCDEF']),
('Сопровождение',[f"={I('fte')}*{I('sal')}*12*(1+{I('soc')})"]*5),
('Интернет и резервные копии',[f"={I('misc')}"]*5),
('Облачный сервер',[0,0,vm('c1','m1'),vm('c1','m1'),vm('c2','m2')]),
('API',[0]+[f"={P(5)}*{I('Q')}"]*2+[f"={P(12)}*{I('Q')}",0]),
('Лицензии',[0]*5),
('Итого OPEX в год',[f"=SUM({c}6:{c}13)" for c in 'BCDEF']),
('Обучение реранкера, руб. разово',[f"={I('ttrain')}/60*({I('pload')}/1000*{I('tar')}+{I('lap')}/{I('life')}/{I('hours')})"]*5),
('TCO за 3 года по формуле методички',[f"={c}5+3*{c}14" for c in 'BCDEF']),
('TCO за 3 года без двойного учёта',[f"={c}5+3*({c}14-{c}6)" for c in 'BCDEF']),
('Себестоимость запроса, руб.',[f"=({c}14+{c}15)/{I('Q')}" for c in 'BCDEF']),
('в том числе без сопровождения, руб.',[f"=({c}14+{c}15-{c}9)/{I('Q')}" for c in 'BCDEF'])]
for i,(n,vals) in enumerate(T,5):
    b=i in(14,16,18); put(v,i,1,n,font=B if b else BLK)
    for j,x in enumerate(vals,2):
        lk=isinstance(x,str) and 'Исходные' in x or isinstance(x,str) and 'Цены' in x
        put(v,i,j,x,R2 if i in(15,18,19) else R0,B if b else GRN if lk else BLK,SEC if b else None)
for k,t in enumerate(['В формуле методички TCO = CAPEX + 3 × OPEX, а OPEX уже содержит амортизацию, поэтому цена ноутбука учтена дважды. Строка «без двойного учёта» это исправляет.',
 'Обучение: электричество и износ ноутбука за время обучения. Данные открытые, вопросы сгенерированы LLM по имеющейся подписке, отдельно не оплачивались.'],21): v.cell(k,1,t).font=G
v.freeze_panes='B5'
# ---------- 4. безубыточность и эффект ----------
e=sheet('Безубыточность и эффект',[58,18,20,24,24],'Когда своя LLM выгоднее API','Точка безубыточности: число запросов в год, после которого вариант 1 (ноутбук + Qwen) дешевле варианта «облачный сервер + API».')
head(e,4,['API','Руб. за запрос','Разница с электричеством, руб.','Безубыточность к облаку + API, запросов в год','Q* по формуле методички, запросов в год']); e.row_dimensions[4].height=46
fix=f"(Варианты!$B$14-{extra}-(Варианты!$D$14-Варианты!$D$12))"
for i,(n,rw) in enumerate([(x[0],k) for k,x in enumerate(rows,5)]+[('Alice AI LLM Flash (Яндекс)',12),('YandexGPT Pro 5.1',13)],5):
    put(e,i,1,n); put(e,i,2,f"={P(rw)}",R4,GRN); put(e,i,3,f"=B{i}-($B$16)",R4)
    put(e,i,4,f"={fix}/C{i}",'#,##0',GRN); put(e,i,5,f"=Варианты!$B$14/C{i}",'#,##0',GRN)
put(e,16,1,'Переменные затраты своей LLM: электричество сверх простоя, руб. за запрос'); put(e,16,2,f"={extra}/{I('Q')}",R4,GRN)
put(e,17,1,'Предел ноутбука: ответов LLM в год при работе подряд'); put(e,17,2,f"={I('hours')}*3600/{I('tllm')}",'#,##0',GRN)
put(e,18,1,'Загрузка ноутбука ответами LLM'); put(e,18,2,f"={I('Q')}/B17",'0.0%',GRN)
for c in range(1,6): e.cell(20,c).fill=SEC
e['A20']='Условный эффект'; e['A20'].font=B
E_=[('Стоимость минуты специалиста, руб.',f"={I('sal')}*12*(1+{I('soc')})/{I('hours')}/60",R2),
('Экономия времени в год с учётом доли верных ответов, руб.',f"={I('Q')}*{I('min')}*{I('ok')}*B21",R0),
('Чистый эффект в год, вариант 1, руб.','=B22-Варианты!B14',R0),
('Окупаемость ноутбука, месяцев','=Варианты!B5/B23*12','0.0'),
('ROI за 3 года (по TCO методички)','=(3*B22-Варианты!B16)/Варианты!B16','0%'),
('Сколько секунд на вопрос нужно экономить, чтобы выйти в ноль',f"=Варианты!B14/{I('Q')}/{I('ok')}/B21*60",'0')]
for i,(n,f,m) in enumerate(E_,21): put(e,i,1,n); put(e,i,2,f,m)
# ---------- 5. чувствительность ----------
c=sheet('Чувствительность',[34,11,11,13,11,11,17,17,17,17,15,15],'Анализ чувствительности','Меняется один параметр, остальные базовые. Вариант 1: ноутбук + Qwen. Вариант 3: облако + OpenAI Luna.')
head(c,4,['Сценарий','Нагрузка, ×','Тариф, ×','Сопровож-дение, ×','Цена API, ×','Срок службы, лет','OPEX 1, руб./год','TCO 1, руб.','OPEX 3, руб./год','TCO 3, руб.','Запрос 1, руб.','Запрос 3, руб.']); c.row_dimensions[4].height=32
base=dict(q=1,t=1,s=1,a=1,l=f"={I('life')}")
SC=[('Базовый',{}),('Нагрузка 0,5×',dict(q=.5)),('Нагрузка 2×',dict(q=2)),('Электричество −30 %',dict(t=.7)),('Электричество +30 %',dict(t=1.3)),
('Сопровождение −30 %',dict(s=.7)),('Сопровождение +30 %',dict(s=1.3)),('Цена API −30 %',dict(a=.7)),('Цена API +30 %',dict(a=1.3)),('Срок службы 2 года',dict(l=2)),('Срок службы 5 лет',dict(l=5))]
for i,(n,ch) in enumerate(SC,5):
    q={**base,**ch}; put(c,i,1,n)
    for j,k in enumerate('qtsal',2): put(c,i,j,q[k],'0.0' if k!='l' else '0',GRN if isinstance(q[k],str) else BLUE,YEL if k in ch else None)
    put(c,i,7,f"={I('lap')}/F{i}+C{i}*({idle}+B{i}*{extra})+Варианты!$B$8+D{i}*Варианты!$B$9+Варианты!$B$10",R0,GRN)
    put(c,i,8,f"={I('lap')}+3*G{i}",R0)
    put(c,i,9,f"=Варианты!$D$11+D{i}*Варианты!$D$9+Варианты!$D$10+B{i}*E{i}*Варианты!$D$12",R0,GRN)
    put(c,i,10,f"=3*I{i}",R0)
    put(c,i,11,f"=(G{i}+Варианты!$B$15)/({I('Q')}*B{i})",R2,GRN); put(c,i,12,f"=(I{i}+Варианты!$D$15)/({I('Q')}*B{i})",R2,GRN)
c.freeze_panes='B5'
for w in wb: 
    w.page_setup.orientation='landscape'; w.page_setup.fitToWidth=1; w.page_setup.fitToHeight=0; w.sheet_properties.pageSetUpPr.fitToPage=True
wb._sheets=[wb[n] for n in ['Варианты','Цены API','Безубыточность и эффект','Чувствительность','Исходные данные']]
wb.save(Path(__file__).with_name('economics.xlsx'))
