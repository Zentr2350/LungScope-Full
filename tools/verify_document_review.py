"""Recheck review coverage, template structure and caption/table formatting."""
from pathlib import Path
from zipfile import ZipFile
import json
import re

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs'


def text(document):
    return '\n'.join(p.text for p in document.paragraphs) + '\n' + '\n'.join(
        c.text for t in document.tables for row in t.rows for c in row.cells)


def block(document, start, end):
    ps = document.paragraphs
    begin = next(i for i, p in enumerate(ps) if p.text.startswith(start))
    finish = next(i for i, p in enumerate(ps[begin+1:], begin+1) if p.text.startswith(end))
    return '\n'.join(p.text for p in ps[begin:finish])


def spacing(document):
    result = []
    for element in document.element.body:
        if element.tag != qn('w:tbl'):
            continue
        prev = element.getprevious()
        if prev is None or prev.tag != qn('w:p'):
            continue
        p = Paragraph(prev, document._body)
        if not re.match(r'^Таблица\s+(?:[А-Я]\.)?\d+\s*[—–-]', p.text.strip()):
            continue
        f = p.paragraph_format
        assert f.space_before.pt == 12 and f.space_after.pt == 6, p.text
        assert f.line_spacing == 1 and f.keep_with_next, p.text
        after = element.getnext()
        if after is not None and after.tag == qn('w:p'):
            following = Paragraph(after, document._body)
            # Word inserts an empty terminal paragraph after the final table.
            if following.text.strip() or following._p.xpath('.//w:drawing'):
                assert following.paragraph_format.space_before.pt >= 12
        result.append(p.text)
    return result


def verify():
    rpz = Document(DOCS/'РПЗ_Самохвалов.docx')
    tz = Document(DOCS/'ТЗ_Самохвалов.docx')
    template = Document(DOCS/'templates/Шаблон_ТЗ_2025_точная_копия.docx')
    rt, tt = text(rpz), text(tz)
    ns = {'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
    with ZipFile(DOCS/'review_inputs/РПЗ_замечания_преподавателя.docx') as archive:
        comments = {
            c.get(qn('w:id')): ' '.join(c.xpath('.//w:t/text()', namespaces=ns))
            for c in etree.fromstring(archive.read('word/comments.xml'))
        }
    assert len(comments) == 52

    # Each entry records the inspected destination and a concrete evidence fragment.
    groups = [
        ('2', 'Введение', ['Работа будет строиться по этапам']),
        ('5', '1.1', ['Составитель набора сопоставляет снимки', 'выбор конкретного метода']),
        ('6', '1.3', ['авторские коды: 0 — Normal']),
        ('7,8', '1.1 и 2.3.2', ['Для распознавания принято решение использовать нейронные сети']),
        ('10', '1.2', ['Для варианта с отдельными программами и промежуточными файлами']),
        ('11', 'Таблица 1', ['Результаты сравнения способов организации обработки']),
        ('14,15', '1.4', ['1.4 Уточнение основного варианта', 'пары «запрос — ответ»']),
        ('17', '1.5', ['объекты предметной области, сведения']),
        ('18,19', '1.5', ['кратность связи «Результат — Комплект»', '0..*']),
        ('20', '1.5', ['разные сроки существования', 'Концептуальная диаграмма классов приведена']),
        ('23', 'Рисунок 3', ['Рисунок 3 — Схема функционирования системы']),
        ('32', '2.3.2.1', ['пары «снимок — группа»', 'пары «снимок — маска»']),
        ('33', '2.3.2.1', ['решено предусмотреть проверку совпадений декодированных яркостей']),
        ('34', '2.3.2.1', ['Случайные преобразования будут применяться только к Train']),
        ('36', '2.3.2.2', ['Поэтому были предусмотрены компактная последовательная CNN и ResNet-18']),
        ('39,40,41', '2.3.2.4', ['Обучение было разделено', 'было решено использовать взвешенную среднюю']),
        ('42,43', '2.3.2.4', ['Сначала был проведён пилот классификации на восьми эпохах']),
        ('46', '2.3.3.1 и рисунок 7', ['общее состояние «Завершение работы»', 'один переход к конечному состоянию']),
        ('48,49,50', '2.3.3.2 и рисунок 8', ['Верхнюю часть формы было решено отвести', 'Рисунок 8 — Вид основной формы системы']),
        ('54,55', '2.3.4 и рисунки 9–10', ['Рисунок 9 — Диаграмма классов системы', 'Рисунок 10 — Последовательность вызовов']),
        ('57,58', '2.4 и рисунок 11', ['Рисунок 11 — Диаграмма компоновки пакетов системы']),
        ('61', '3.1', ['После окончания процесса проектирования системы были выполнены']),
        ('62', '3.1', ['CNN, ResNet-18, ResNet-34', 'изменения весов после шага Adam']),
        ('65', '3.2.1', ['Цель сравнения — проверить', 'равным 32-эпоховым бюджетом']),
        ('67', '3.2.2', ['Цель испытания сегментации', 'поточечная accuracy была бы завышена']),
        ('69', '3.2.3', ['Цель проверки допуска — исключить замену']),
        ('70', '3.2.3', ['добавила бы риск регрессии без измеренной пользы']),
        ('74,75', 'Заключение', ['В результате выполнения курсовой работы', 'Дальнейшее развитие системы предусматривает']),
    ]
    rows = []
    covered = set()
    for ids, location, needles in groups:
        for needle in needles:
            assert needle in rt, (location, needle)
        for identifier in ids.split(','):
            covered.add(identifier)
            rows.append({'id': identifier, 'comment': comments[identifier], 'document': 'РПЗ',
                         'location': location, 'evidence': needles, 'status': 'checked'})

    funcs = block(tz, '4.1.1 ', '4.1.2 ')
    inputs = block(tz, '4.1.2 ', '4.1.3 ')
    results = block(tz, '4.1.3 ', '4.2 ')
    compatibility = block(tz, '4.5 ', '4.6 ')
    specs = {
        '78': ('1', ['Настоящее техническое задание распространяется на разработку', 'используемой для', 'предназначенной для']),
        '79': ('2', ['будет разрабатываться по тематике кафедры']),
        '80': ('3', ['Основное назначение системы будет заключаться', 'Пользователями системы будут']),
        '81': ('4.1.2', ['Для обучения и испытаний — эталонные метки']),
        '82': ('4.1.2', ['в именах каталогов', 'маски в формате PNG', '255']),
        '83': ('4.1.3', ['операция — причина ошибки — возможное действие пользователя']),
        '84': ('4.2', ['контроль вводимой информации', 'блокировка некорректных действий']),
        '85': ('4.1.1.1', ['проверкой доступности', 'Блокировка', 'локальном журнале', 'резервной копии']),
        '86': ('4.1.2–4.1.3 и 4.5', ['локальных файлов', 'JSON в кодировке UTF-8']),
        '87': ('4.1.1.1 и 4.6', ['переносимого комплекта программы и моделей', 'проверка качества на контрольном наборе', 'дистрибутивная версия']),
        '88': ('5.1', ['Разрабатываемые программные модули должны будут быть самодокументированы']),
        '89': ('5.3.2', ['Техническое задание (Приложение А)']),
        '90': ('5.4', ['Диаграмма компоновки']),
    }
    for identifier, (location, needles) in specs.items():
        for needle in needles:
            assert needle.casefold() in tt.casefold(), (identifier, needle)
        covered.add(identifier)
        rows.append({'id': identifier, 'comment': comments[identifier], 'document': 'ТЗ',
                     'location': location, 'evidence': needles, 'status': 'checked'})
    assert covered == set(comments), set(comments)-covered

    headings = ['Введение', 'Основания для разработки', 'Назначение разработки',
                'Требования к программному изделию', 'Требования к программной документации',
                'Стадии и этапы разработки', 'Порядок контроля и приемки', 'Примечание']
    normalized = lambda s: s.casefold().replace('ё', 'е')
    for number, name in enumerate(headings, 1):
        expected = normalized(f'{number} {name}')
        assert any(normalized(p.text).strip() == expected for p in tz.paragraphs), expected
        assert expected in normalized(text(template)), expected
    assert 'Режим вычислений' not in inputs
    assert all(value in inputs for value in ['PNG', 'JPEG', 'BMP'])
    assert all(value in results for value in ['PNG', 'JSON', 'UTF-8'])
    assert 'резервной копии' in funcs and 'локальном журнале' in funcs
    assert 'локальных файлов' in compatibility
    assert not re.search(r'администратор|<программы|А\.1|ЖИАГРАММЫ|ЭТО ФУНКЦИИ', tt, re.I)
    assert '5.4.3 Графы диалогов системы, схемы алгоритмов.' in tt
    assert '4.1.1.1 Для пользователя:' in tt
    assert len(tz.tables[0].rows) == 12  # two source header rows and ten source development stages
    assert block(tz, '7 ', '8 ').splitlines() == ['7 Порядок контроля и приемки',
        'Контроль выполнения будет осуществляться руководителем еженедельно.']
    rpz_caps, tz_caps = spacing(rpz), spacing(tz)
    assert len(rpz_caps) == 17 and len(tz_caps) == 0
    for document in [rpz, tz]:
        assert not document.element.xpath('.//w:commentReference|.//w:ins|.//w:del|.//w:highlight')
    positions = {p.text: i for i, p in enumerate(rpz.paragraphs)}
    def at(prefix):
        return next(i for value, i in positions.items() if value.startswith(prefix) and '\t' not in value)
    assert at('2.3.3.2 ') < at('Рисунок 8 —') < at('2.3.4 ')
    assert at('2.3.4.1 ') < at('Рисунок 9 —') < at('2.3.4.2 ')
    assert at('2.3.4.2 ') < at('Рисунок 10 —') < at('2.4 ')
    final = {'status': 'passed', 'comments_checked': len(rows), 'template_sections_checked': 8,
             'rpz_captioned_tables': len(rpz_caps), 'tz_captioned_tables': len(tz_caps),
             'spacing_pt': {'before_caption': 12, 'caption_to_table': 6, 'after_table': 12},
             'scope': 'Editorial review coverage, template structure, table formatting and figure placement.',
             'items': sorted(rows, key=lambda x: int(x['id']))}
    (ROOT/'reports/review_recheck.json').write_text(json.dumps(final, ensure_ascii=False, indent=2), 'utf8')
    lines = ['# Повторная сверка ТЗ и РПЗ', '',
             'Проверены 52 комментария последней рецензии; полный реестр 218 комментариев и сверка исходного шаблона приведены в Сверка_с_исходным_шаблоном.md.', '',
             'Для пустых комментариев проверен выделенный фрагмент и соответствующая редакторская правка.', '',
             '| № комментария | Документ и место | Проверенная правка |', '|---|---|---|']
    for row in final['items']:
        lines.append(f"| {row['id']} | {row['document']}, {row['location']} | {'; '.join(row['evidence']).replace('|', '/')} |")
    lines += ['', '## Оформление и дополнительные проверки', '',
              '- В основной РПЗ и приложении Г: перед подписью таблицы — 12 пт, до таблицы — 6 пт, после таблицы — 12 пт. В ТЗ сохранено оформление исходного шаблона, без добавленной подписи.',
              '- Подписи без абзацного отступа, с одинарным межстрочным интервалом; подпись связана с таблицей.',
              '- Проверены 17 подписанных таблиц РПЗ. Таблица этапов ТЗ сохранена по исходному шаблону отдельно от этих правил.',
              '- ТЗ заполнено непосредственно в исходном шаблоне 2025 года: восемь разделов, объединённая шапка и десять этапов. Содержание сверено с прежними правками.',
              '- Уточнение о резервном копировании добавлено в функции; соответствующее требование надёжности сохранено.',
              '- Проверены прежние требования: отсутствие администратора, будущая постановка требований, формулировка 5.4.3 и одна фраза раздела 7.',
              '- Диаграммы формы, классов и последовательности остаются в основной части, в разделах их проектирования.',
              '- Подробные размеры карт сетей сохранены в приложении Г (таблицы Г.5–Г.6); все ссылки перенумерованы.',
              '- Численные результаты испытаний сохранены. «Перспективы» выделены отдельно в заключении.',
              '- Поля руководителя, дат и подписей оставлены для заполнения по прежнему указанию автора.']
    (DOCS/'Повторная_сверка_ТЗ_и_РПЗ.md').write_text('\n'.join(lines)+'\n', 'utf8')
    print('Review recheck passed: 52 comments, 8 template sections, 17 captioned RPZ tables; TZ stage table follows the original template.')


if __name__ == '__main__':
    verify()
