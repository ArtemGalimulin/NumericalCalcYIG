"""Полная серия проверок в новой папке."""
from experiment import run
if __name__=='__main__':
    for tag in ['A3500','B3500','A3450','A3550','B3450','B3550']:
        run(tag)
    run(name='wide',noise=.008)
    run(name='low',noise=.003)
    run(name='cap',cap=26)
    run(name='tau',tau=1.6)
