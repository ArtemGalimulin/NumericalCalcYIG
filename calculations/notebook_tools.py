"""Одинаковое оформление таблиц в трёх исследовательских ноутбуках."""
from html import escape
from IPython.display import HTML, display

def table(headers, rows):
    """Вывести небольшую таблицу без зависимости от pandas."""
    def row(values, tag):
        return '<tr>' + ''.join(f'<{tag}>{escape(str(v))}</{tag}>' for v in values) + '</tr>'
    display(HTML('<table><thead>' + row(headers,'th') + '</thead><tbody>'
                 + ''.join(row(r,'td') for r in rows) + '</tbody></table>'))
