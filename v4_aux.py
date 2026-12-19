from v4_score import *
def time4(k,c,seen):
    x=read4(k,'history')
    return np.concatenate([x,norm(x)[:,:,[0,1,3,4,5,6,10,11,13]]],2)
if __name__=='__main__':branch('history',time4)
