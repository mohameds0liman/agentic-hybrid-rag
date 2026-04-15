import uvicorn
  






if __name__ =="__main__":

    uvicorn.run("app:app",host= "127.0.0.1", port= 8000 , reload=False)




#Error
# "detail": "Searching Points failed : string indices must be integers, not 'str'"
