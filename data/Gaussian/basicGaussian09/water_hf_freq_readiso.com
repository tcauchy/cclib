%Chk=water_hf_freq_readiso
#P HF/STO-3G Opt

Water, optimization

0 1
O
H 1 R1
H 1 R1 2 A1

R1=0.99
A1=106.0

--Link1--
%Chk=water_hf_freq_readiso
#P HF/STO-3G Freq=ReadIso Geom=AllCheck Guess=Read

298.15 1.0 0.97
16
1
1

