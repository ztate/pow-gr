// SPDX-License-Identifier: MIT
// Drives github.com/synaptecltd/slipstream v1.0.0 on raw int32 samples.
// Input file: int32 LE header [n, ch, fs, frame] then n*ch int32 samples (row-major).
// mode "encode": writes each message as uint32 LE length + bytes to out, and checks the
//                reference decoder reproduces the input.
// mode "decode": reads messages (same framing) made by another encoder from out, decodes them with
//                the reference decoder and reports whether they reproduce the input.
package main

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"

	"github.com/google/uuid"
	"github.com/synaptecltd/slipstream"
)

func main() {
	mode, in, out := os.Args[1], os.Args[2], os.Args[3]
	raw, err := os.ReadFile(in)
	if err != nil {
		panic(err)
	}
	hdr := make([]int32, 4)
	for i := range hdr {
		hdr[i] = int32(binary.LittleEndian.Uint32(raw[4*i:]))
	}
	n, ch, fs, frame := int(hdr[0]), int(hdr[1]), int(hdr[2]), int(hdr[3])
	x := make([]int32, n*ch)
	for i := range x {
		x[i] = int32(binary.LittleEndian.Uint32(raw[16+4*i:]))
	}
	id := uuid.Nil
	dec := slipstream.NewDecoder(id, ch, fs, frame)
	bad := 0
	check := func(msg []byte, start int) int {
		if err := dec.DecodeToBuffer(msg, len(msg)); err != nil {
			panic(err)
		}
		cnt := frame
		if n-start < cnt {
			cnt = n - start
		}
		for i := 0; i < cnt; i++ {
			for c := 0; c < ch; c++ {
				if dec.Out[i].Int32s[c] != x[(start+i)*ch+c] {
					bad++
				}
			}
		}
		return cnt
	}
	if mode == "encode" {
		f, _ := os.Create(out)
		defer f.Close()
		enc := slipstream.NewEncoder(id, ch, fs, frame)
		start, inMsg := 0, 0
		emit := func(buf []byte, length int) {
			msg := append([]byte(nil), buf[:length]...)
			binary.Write(f, binary.LittleEndian, uint32(length))
			f.Write(msg)
			start += check(msg, start)
		}
		for i := 0; i < n; i++ {
			d := slipstream.DatasetWithQuality{T: 0, Int32s: x[i*ch : (i+1)*ch], Q: make([]uint32, ch)}
			buf, length, err := enc.Encode(&d)
			if err != nil {
				panic(err)
			}
			inMsg++
			if length > 0 {
				emit(buf, length)
				inMsg = 0
			}
		}
		if inMsg > 0 {
			buf, length, _ := enc.EndEncode()
			emit(buf, length)
		}
	} else {
		f, _ := os.Open(out)
		defer f.Close()
		start := 0
		for start < n {
			var length uint32
			if err := binary.Read(f, binary.LittleEndian, &length); err != nil {
				if err == io.EOF {
					break
				}
				panic(err)
			}
			msg := make([]byte, length)
			io.ReadFull(f, msg)
			start += check(msg, start)
		}
	}
	fmt.Printf("ok mismatched_values=%d\n", bad)
}
