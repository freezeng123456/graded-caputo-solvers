from bench75 import *
import cost74,audit74

if __name__=='__main__':
    install()
    hashes()
    root=HOME/'results'/'held'
    cost74.summary(root,ARMS)
    for i in range(2):
        out=HOME/'results'/f'checked{i}.jsonl'
        audit74.audit(i,root,out,ARMS,problem=old.instance)
        audit74.summarize(out)

