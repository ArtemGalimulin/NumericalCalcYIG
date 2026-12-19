"""Уточнить оценки воспроизводимости при том же объёме расчёта, что для первой записи."""
from experiment import run
if __name__=='__main__':
    run(tag='B3500',name='long',replicas=6,steps=800000,burn=60000,thin=100)
