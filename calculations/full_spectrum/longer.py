"""Длинный контроль на основном спектре с обменом состояний."""
from experiment import run
if __name__=='__main__':
    run(name='long',replicas=6,steps=800000,burn=60000,thin=100)
