"""Обмен состояниями между шестью уровнями шума. Анализируем только нижний."""
from experiment import run
if __name__=='__main__':
    run(name='pt',replicas=6,steps=280000,burn=50000)
    run(name='free',replicas=5,tau=0,steps=160000,burn=50000)
    run(tag='B3500',name='pt',replicas=6,steps=180000,burn=50000)
