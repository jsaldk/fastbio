# Derived from tools/foldseek-fast/csrc/fs_weights.h and fs_3di.c and
# tools/foldseek-fast/src/structure.rs at 07af22e3, GPL-3.0-only.
# van Kempen et al. 3Di VQ-VAE encoder.
aa_names:
    .ascii "ALAA"
    .ascii "ARGR"
    .ascii "ASNN"
    .ascii "ABAA"
    .ascii "ASPD"
    .ascii "ASXB"
    .ascii "CYSC"
    .ascii "CSHS"
    .ascii "GLNQ"
    .ascii "GLUE"
    .ascii "GLXZ"
    .ascii "GLYG"
    .ascii "HISH"
    .ascii "ILEI"
    .ascii "LEUL"
    .ascii "LYSK"
    .ascii "METM"
    .ascii "MSEM"
    .ascii "ORNA"
    .ascii "PHEF"
    .ascii "PROP"
    .ascii "SERS"
    .ascii "THRT"
    .ascii "TRYW"
    .ascii "TRPW"
    .ascii "TYRY"
    .ascii "UNKX"
    .ascii "VALV"
    .ascii "SECC"
    .ascii "PYLO"
    .ascii "SEPS"
    .ascii "TPOT"
    .ascii "PCAE"
    .ascii "CSOC"
    .ascii "PTRY"
    .ascii "KCXK"
    .ascii "CSDC"
    .ascii "LLPK"
    .ascii "CMEC"
    .ascii "MLYK"
    .ascii "DALA"
    .ascii "TYSY"
    .ascii "OCSC"
    .ascii "M3LK"
    .ascii "FMEM"
    .ascii "ALYK"
    .ascii "HYPP"
    .ascii "CASC"
    .ascii "CROT"
    .ascii "CSXC"
    .ascii "DPRP"
    .ascii "DGLE"
    .ascii "DVAV"
    .ascii "CSSC"
    .ascii "DPNF"
    .ascii "DSNS"
    .ascii "DLEL"
    .ascii "HICH"
    .ascii "NLEL"
    .ascii "MVAV"
    .ascii "MLZK"
    .ascii "CR2G"
    .ascii "SARG"
    .ascii "DARR"
    .ascii "DLYK"
    .ascii "YCMC"
    .ascii "NRQM"
    .ascii "CGUE"
    .ascii "0TDD"
    .ascii "MLEL"
    .ascii "DASD"
    .ascii "DTRW"
    .ascii "CXMM"
    .ascii "TPQY"
    .ascii "DCYC"
    .ascii "DSGN"
    .ascii "DTYY"
    .ascii "DHIH"
    .ascii "MENN"
    .ascii "DTHT"
    .ascii "SACS"
    .ascii "DGNQ"
    .ascii "AIBA"
    .ascii "SMCC"
    .ascii "IASD"
    .ascii "CIRR"
    .ascii "BMTT"
    .ascii "DILI"
    .ascii "FGAE"
    .ascii "PHIF"
    .ascii "CRQQ"
    .ascii "SMEM"
    .ascii "GHPG"
    .ascii "MHOM"
    .ascii "NEPH"
    .ascii "TRQW"
    .ascii "TOXW"
    .ascii "ALCA"
    .ascii "SCHC"
    .ascii "MDOA"
    .ascii "MAAA"
    .ascii "GYSS"
    .ascii "MK8L"
    .ascii "CR8H"
    .ascii "KPIK"
    .ascii "SCYC"
    .ascii "DHAS"
    .ascii "OMYY"
    .ascii "CAFC"
    .ascii "0AFW"
    .ascii "SNNN"
    .ascii "MHSH"
    .ascii "MLUL"
    .ascii "SNCC"
    .ascii "PHDD"
    .ascii "B3EE"
    .ascii "MEAF"
    .ascii "MEDM"
    .ascii "OASS"
    .ascii "GL3G"
    .ascii "FVAV"
    .ascii "PHLF"
    .ascii "CRFT"
    .ascii "BFDD"
    .ascii "MEQQ"
    .ascii "DABA"
    .ascii "AGMR"
    .long 0
.balign 16
centroids:
    .quad 0xbff12a9930be0ded, 0xbfd70a3d70a3d70a
    .quad 0xbfc15b573eab367a, 0xbffe432ca57a786c
    .quad 0x3fdfaacd9e83e426, 0xbfdae978d4fdf3b6
    .quad 0xbfef98c7e28240b8, 0x3fea027525460aa6
    .quad 0xbffa97f62b6ae7d5, 0xbfdb41f212d77319
    .quad 0x40011d7dbf487fcc, 0x3fa8e219652bd3c3
    .quad 0x3ff8e48e8a71de6a, 0xbfc33d07c84b5dcc
    .quad 0x400757dbf487fcb9, 0x3ff24c985f06f694
    .quad 0xc0070d1b71758e22, 0x3fefdbf487fcb924
    .quad 0xbff23d70a3d70a3d, 0xc0000ded288ce704
    .quad 0x40099eb851eb851f, 0x3ffbc504816f0069
    .quad 0x3ffc6e2eb1c432ca, 0xbff4dbf487fcb924
    .quad 0x3fe6154c985f06f7, 0xbff4161e4f765fd9
    .quad 0xbff1b295e9e1b08a, 0xbff56f694467381d
    .quad 0x4001322d0e560419, 0xbfe9b22d0e560419
    .quad 0x400272b020c49ba6, 0xbff7fb15b573eab3
    .quad 0x40046ae7d566cf42, 0x3fe358e219652bd4
    .quad 0x3fe8ea4a8c154c98, 0xc00153f7ced91687
    .quad 0xc0026c8b43958106, 0x3fd867381d7dbf48
    .quad 0x3ff076c8b4395810, 0x3fec1205bc01a36e
.balign 32
L0_W:
    .long 0xbf0c781a, 0x3bea1fea, 0xc03366e0, 0xbf13bc87, 0x3e6e007a
    .long 0x3ee1fe0b, 0x3eda7dc0, 0x3dbd2c0e, 0xbe2e6d54, 0xbe943e65
    .long 0xbe33d17d, 0x3d2ef716, 0xbf5167f7, 0xbe421fac, 0x3e1d9297
    .long 0x3df5480a, 0x3ef39e15, 0xbdc11c69, 0xbe4be0ab, 0xbe3a9b07
    .long 0x3df79505, 0x3ec0a00b, 0x3ec56725, 0x3e9e9039, 0x3e1f01f6
    .long 0x3eeb1e32, 0x3f33bbd9, 0xbdaeb0ef, 0xbe1c5280, 0xbe88a145
    .long 0xbdeb2d77, 0xbe8876d3, 0xbe886bbb, 0xbdcb0684, 0x3e7e3944
    .long 0xbd1aa401, 0xbe40d435, 0xbd2090b2, 0x3ed143a5, 0x3e99a0b9
    .long 0xbebcd1e4, 0x3e45b5f8, 0x3e5aa150, 0xbeb1fd04, 0x3cc4033f
    .long 0xbdb50f8a, 0xbf04318e, 0xbec40606, 0xbe0dbf2b, 0xbdb8df60
    .long 0xbe9a73ef, 0x3e9b08d0, 0x3e4abe07, 0xbe67c407, 0x3e1375c7
    .long 0xbe205c38, 0xbee36f34, 0xbe764826, 0x3cf2e790, 0xbdd6f721
    .long 0xbde8336d, 0x3e00e4b1, 0x3dd7057e, 0xbddb6dee, 0x3e0c7dd3
    .long 0xbe1fcd6e, 0x3db2ec16, 0x3ede16ff, 0xbd4c1535, 0x3c85a875
    .long 0xbeb7179b, 0xbc0f13ce, 0x3d8d371f, 0xbe8191fd, 0xbe4061af
    .long 0xbd3f2a69, 0xbd8a9a21, 0xbdc4df20, 0xbe935929, 0xbe879776
    .long 0x3e3f924c, 0x3e0a4cec, 0x3d9e5e89, 0xbeac07c5, 0xbe16e79e
    .long 0xbdaa54d2, 0x3e697991, 0xbe17e2ae, 0xbe52f399, 0x3ec79b10
    .long 0x3d84144e, 0x3e493a68, 0xbdb45ed1, 0x3dbc74c5, 0xbdb4e538
    .long 0xbe51dc05, 0xbe211ae1, 0xbdd467a2, 0xbc8a8ff4, 0xbdd5d5bc
.balign 32
L0_B:
    .long 0x400667c4, 0xbdff2b18, 0x3f19c3cd, 0x3fb52087, 0x3f5ffd76
    .long 0xbdf265d5, 0xbf67191e, 0x3e636ef4, 0x3fde2f53, 0x3fa94e20
.balign 32
L1_W:
    .long 0x3f46109b, 0x3f087830, 0x3f28cde5, 0xbf83d926, 0x3fbe9a2e
    .long 0xc02a6371, 0x3f7a06dc, 0xbf3a5425, 0xbf7baef2, 0xbf53313a
    .long 0x3f0dcd2e, 0x3f5c1a78, 0x3e9d5e47, 0xbfbeda9d, 0xbfa09653
    .long 0x3e126e7d, 0x3f85498f, 0x3ebad390, 0xbf9669d5, 0x3fabaae4
    .long 0xbf04ecf4, 0xbda585a7, 0xbf411ba9, 0x3d98712f, 0xbf8ebf93
    .long 0xbe01abe5, 0x3f2d294f, 0x3e9245e8, 0xbf1346d2, 0xbf91481f
    .long 0x3fb0d416, 0xbeaef22e, 0xbe276a54, 0x3f0e2a50, 0x3e392d0d
    .long 0xbfef4216, 0xbfaed3f0, 0x3f070d9d, 0x3e8d1868, 0x3f9becf8
    .long 0x3f0efc50, 0x3dae00ac, 0xbf3c9619, 0xbf8c48bf, 0x3f3e422c
    .long 0x3fc0a495, 0x3f80e48b, 0xbec7ef0f, 0x3fc9340a, 0x3f38df07
    .long 0x3ecd1a5c, 0xbf20e671, 0xbebfdc22, 0x3fa8ff66, 0x3f7896c3
    .long 0xbf28da07, 0x3fb13489, 0xc0252abc, 0x3ddc4bdf, 0x3edc7a38
    .long 0x3f63f49a, 0x4013b3ba, 0x3f8bbe02, 0x3fdbe4a5, 0x3f399279
    .long 0x3de32461, 0xbda06d6c, 0xbf583ed1, 0xbf86fb27, 0x3f32c8f4
    .long 0x3fd5291e, 0xbe9d079c, 0xbe7d73e9, 0xbf92835b, 0xbe8a433a
    .long 0xbd7a298d, 0x3fe47771, 0xbee92d61, 0x3e04d672, 0xbf69c309
    .long 0xc0014f2b, 0xbf2c341c, 0xbe9b8e9a, 0xbf481124, 0xbf4895b4
    .long 0x3f11644e, 0xbeacb260, 0x3f3ff630, 0xbd9fbb3b, 0xc024d0cf
    .long 0xbdcf34eb, 0xc013580a, 0x3f67d8db, 0x3fd7ab88, 0xc063ffcb
    .long 0x3fc284c2, 0x3f9457ef, 0x3ea0b3f2, 0x3fac1c60, 0x3f8e7263
.balign 32
L1_B:
    .long 0xbfee8c4a, 0x3f0b4948, 0x3f0f2db4, 0x3face870, 0x3f811dc9
    .long 0xbda34800, 0xc0210cde, 0x3f5aa889, 0x3f909f0e, 0xbf530fba
.balign 32
L2_W:
    .long 0x3ec0d687, 0x3ea9c82e, 0xbed8e83e, 0xbe5972f6, 0xbf0e3626
    .long 0x3e1b9df2, 0x3f0d140d, 0xbed9ecec, 0xbedac733, 0x3f70a899
    .long 0xbe4f0f2f, 0x3f5f068d, 0x3d03761e, 0xbefa3974, 0xbee630ee
    .long 0xbf1a3edf, 0x3f03730e, 0xbf014008, 0x3e85406a, 0x3f43fa09
.balign 32
L2_B:
    .long 0x3f0b117d, 0xbeb9859c
.balign 32
third: .quad 0x3fd5555555555555, 0x3fd5555555555555, 0x3fd5555555555555, 0x3fd5555555555555
.balign 32
neg_third: .quad 0xbfd5555555555555, 0xbfd5555555555555, 0xbfd5555555555555, 0xbfd5555555555555
.balign 32
neg_half: .quad 0xbfe0000000000000, 0xbfe0000000000000, 0xbfe0000000000000, 0xbfe0000000000000
.balign 32
root3: .quad 0x3febb67ae8584caa, 0x3febb67ae8584caa, 0x3febb67ae8584caa, 0x3febb67ae8584caa
.balign 32
root8: .quad 0x3fee2b7dddfefa67, 0x3fee2b7dddfefa67, 0x3fee2b7dddfefa67, 0x3fee2b7dddfefa67
.balign 32
bond: .quad 0x3ff889a027525461, 0x3ff889a027525461, 0x3ff889a027525461, 0x3ff889a027525461
.balign 32
cos_a: .quad 0x3d55dcb0d8d66c2f, 0x3d55dcb0d8d66c2f, 0x3d55dcb0d8d66c2f, 0x3d55dcb0d8d66c2f
.balign 32
sin_a: .quad 0xbff0000000000000, 0xbff0000000000000, 0xbff0000000000000, 0xbff0000000000000
.balign 32
omcos: .quad 0x3feffffffffff512, 0x3feffffffffff512, 0x3feffffffffff512, 0x3feffffffffff512
