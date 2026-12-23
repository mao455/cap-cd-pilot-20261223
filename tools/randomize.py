from broker import *
import secrets
names=['W'+secrets.token_hex(3) for _ in range(2)]
roles=['C','D']
secrets.SystemRandom().shuffle(roles)
order=names.copy();secrets.SystemRandom().shuffle(order)
write('prereg/random.json',dict(roles=dict(zip(names,roles)),order=order,names=names,time=datetime.datetime.now().astimezone().isoformat(),method='OS SystemRandom two independent shuffles'))
print(names,order)
