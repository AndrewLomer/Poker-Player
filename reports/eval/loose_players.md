# Loose players on real test decisions: actual vs predicted preflop rates

Built by scripts/diag_loose.py. Stats are the model's inputs (shrunk, earlier hands only). gbm = LightGBM main model; traj = the card model (simulator) averaged over dealt hands. ratio < 1 = model under-predicts.

## unopened: limp rate, all players, by hero_vpip

```
                                             rows  actual    gbm   traj  gbm/actual  traj/actual
unopened: limp, all players, by hero_vpip                                                       
0%-15%                                      47141  0.0272 0.0290 0.0294      1.0637       1.0812
15%-20%                                     74375  0.0345 0.0357 0.0360      1.0337       1.0452
20%-25%                                    109823  0.0396 0.0390 0.0392      0.9868       0.9912
25%-35%                                     91802  0.1066 0.1079 0.1085      1.0124       1.0182
35%-50%                                     49597  0.2449 0.2423 0.2427      0.9897       0.9912
50%-101%                                    27262  0.3036 0.3015 0.3017      0.9929       0.9937
```

## unopened: limp rate, all players, by hero_limp

```
                                             rows  actual    gbm   traj  gbm/actual  traj/actual
unopened: limp, all players, by hero_limp                                                       
0%-5%                                      233626  0.0157 0.0155 0.0156      0.9877       0.9923
5%-10%                                      50585  0.0738 0.0755 0.0757      1.0239       1.0257
10%-20%                                     51291  0.1618 0.1638 0.1647      1.0120       1.0178
20%-35%                                     43042  0.2830 0.2825 0.2840      0.9982       1.0035
35%-55%                                     18254  0.4597 0.4550 0.4558      0.9898       0.9917
55%-101%                                     3202  0.6605 0.6641 0.6646      1.0054       1.0062
```

## unopened: limp rate, hands seen >= 100, by hero_vpip

```
                                                   rows  actual    gbm   traj  gbm/actual  traj/actual
unopened: limp, hands seen >= 100, by hero_vpip                                                       
0%-15%                                            46014  0.0260 0.0282 0.0287      1.0819       1.1005
15%-20%                                           71397  0.0316 0.0330 0.0334      1.0444       1.0569
20%-25%                                          104736  0.0341 0.0341 0.0342      0.9990       1.0026
25%-35%                                           78112  0.0855 0.0874 0.0879      1.0223       1.0277
35%-50%                                           35737  0.2208 0.2204 0.2206      0.9978       0.9989
50%-101%                                          20434  0.2682 0.2660 0.2660      0.9919       0.9920
```

## unopened: limp rate, hands seen >= 100, by hero_limp

```
                                                   rows  actual    gbm   traj  gbm/actual  traj/actual
unopened: limp, hands seen >= 100, by hero_limp                                                       
0%-5%                                            229043  0.0154 0.0152 0.0153      0.9898       0.9953
5%-10%                                            43544  0.0644 0.0684 0.0684      1.0611       1.0617
10%-20%                                           37941  0.1413 0.1464 0.1470      1.0356       1.0400
20%-35%                                           30500  0.2647 0.2646 0.2662      0.9997       1.0057
35%-55%                                           12999  0.4433 0.4390 0.4403      0.9902       0.9932
55%-101%                                           2403  0.6429 0.6491 0.6484      1.0096       1.0085
```

## unopened: raise rate, all players, by hero_vpip

```
                                              rows  actual    gbm   traj  gbm/actual  traj/actual
unopened: raise, all players, by hero_vpip                                                       
0%-15%                                       47141  0.1132 0.1131 0.1123      0.9991       0.9919
15%-20%                                      74375  0.1760 0.1763 0.1770      1.0012       1.0057
20%-25%                                     109823  0.2239 0.2245 0.2246      1.0025       1.0029
25%-35%                                      91802  0.2351 0.2324 0.2321      0.9886       0.9874
35%-50%                                      49597  0.2324 0.2401 0.2401      1.0332       1.0331
50%-101%                                     27262  0.3848 0.3853 0.3836      1.0013       0.9968
```

## unopened: raise rate, hands seen >= 100, by hero_vpip

```
                                                    rows  actual    gbm   traj  gbm/actual  traj/actual
unopened: raise, hands seen >= 100, by hero_vpip                                                       
0%-15%                                             46014  0.1130 0.1128 0.1120      0.9981       0.9905
15%-20%                                            71397  0.1777 0.1775 0.1782      0.9986       1.0029
20%-25%                                           104736  0.2271 0.2275 0.2276      1.0020       1.0023
25%-35%                                            78112  0.2451 0.2420 0.2417      0.9870       0.9860
35%-50%                                            35737  0.2423 0.2515 0.2523      1.0380       1.0410
50%-101%                                           20434  0.4113 0.4144 0.4128      1.0074       1.0035
```

## facing one raise: call rate, all players, by hero_vpip

```
                                                     rows  actual    gbm   traj  gbm/actual  traj/actual
facing one raise: call, all players, by hero_vpip                                                       
0%-15%                                              38580  0.0512 0.0516 0.0478      1.0071       0.9334
15%-20%                                             70728  0.0908 0.0920 0.0883      1.0125       0.9716
20%-25%                                            111223  0.1171 0.1173 0.1139      1.0017       0.9722
25%-35%                                             94785  0.1964 0.1978 0.1891      1.0071       0.9629
35%-50%                                             53918  0.3361 0.3442 0.3266      1.0240       0.9718
50%-101%                                            30766  0.4596 0.4621 0.4545      1.0055       0.9890
```

## facing one raise: call rate, hands seen >= 100, by hero_vpip

```
                                                           rows  actual    gbm   traj  gbm/actual  traj/actual
facing one raise: call, hands seen >= 100, by hero_vpip                                                       
0%-15%                                                    37567  0.0500 0.0507 0.0470      1.0133       0.9390
15%-20%                                                   68052  0.0892 0.0905 0.0869      1.0141       0.9739
20%-25%                                                  106278  0.1142 0.1141 0.1109      0.9990       0.9713
25%-35%                                                   81116  0.1843 0.1859 0.1781      1.0087       0.9665
35%-50%                                                   39140  0.3228 0.3329 0.3166      1.0313       0.9809
50%-101%                                                  22893  0.4390 0.4398 0.4324      1.0017       0.9849
```

## facing one raise: 3-bet rate, all players, by hero_vpip

```
                                                      rows  actual    gbm   traj  gbm/actual  traj/actual
facing one raise: 3-bet, all players, by hero_vpip                                                       
0%-15%                                               38580  0.0407 0.0401 0.0402      0.9834       0.9868
15%-20%                                              70728  0.0491 0.0499 0.0504      1.0168       1.0277
20%-25%                                             111223  0.0640 0.0622 0.0628      0.9716       0.9814
25%-35%                                              94785  0.0590 0.0585 0.0584      0.9915       0.9886
35%-50%                                              53918  0.0535 0.0569 0.0559      1.0650       1.0464
50%-101%                                             30766  0.0906 0.0955 0.0952      1.0547       1.0514
```

## facing one raise: 3-bet rate, hands seen >= 100, by hero_vpip

```
                                                            rows  actual    gbm   traj  gbm/actual  traj/actual
facing one raise: 3-bet, hands seen >= 100, by hero_vpip                                                       
0%-15%                                                     37567  0.0407 0.0401 0.0402      0.9836       0.9880
15%-20%                                                    68052  0.0494 0.0502 0.0508      1.0152       1.0268
20%-25%                                                   106278  0.0646 0.0629 0.0636      0.9743       0.9846
25%-35%                                                    81116  0.0613 0.0602 0.0601      0.9829       0.9803
35%-50%                                                    39140  0.0534 0.0572 0.0562      1.0713       1.0521
50%-101%                                                   22893  0.0949 0.1010 0.1002      1.0638       1.0561
```
