from v4_aux import *
def style4(k,c,seen):
    x=read4(k,'format')
    return np.concatenate((x,norm(x)[:,:,[0,1,2,3,4,5,8,9,12,15,19,20]]),-1)
if __name__=='__main__':branch('format',style4)
