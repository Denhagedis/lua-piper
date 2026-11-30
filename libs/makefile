CC      = gcc
CFLAGS  = -O3 -shared -fPIC
INC     = -I/usr/include/onnxruntime/
LDFLAGS = -L./libs -lonnxruntime -Wl,-rpath,'$$ORIGIN'

SRC     = libpiper_ort.c
TARGET  = libpiper_ort.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): $(SRC)
	$(CC) $(CFLAGS) $(SRC) -o $(TARGET) $(INC) $(LDFLAGS)

clean:
	rm -f $(TARGET)
