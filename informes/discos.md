# Predir i actuar abans de la fallada

*Nicolás Merayo Martos i Sergi Palau Travé. Aprenentatge Computacional, UAB. Dades: Backblaze Drive Stats.*

> A partir de l’estat SMART d’un disc en un moment donat, quina probabilitat hi ha que falli en els propers t dies, quina esperança podem donar a aquests discs i com podem fer servir aquesta informació per saber quins discs s’han de substituir i quan?

*Aquest document reuneix els textos i les figures dels deu quaderns del projecte. Les taules i els gràfics interactius són als quaderns originals.*

## Dades i anàlisi preliminar

En aquest notebook visualitzem les dades i en fem una anàlisi estadística qualitativa per observar el comportament del dataset i extreure'n conclusions preliminars. Fem servir les dades ja processades pels scripts `consolidate.py` i `daily_stats.py` (externs al notebook).

### Les dades

Definim els conceptes següents. Una **fila** correspon al report SMART d'un disc en un dia determinat, amb informació sobre el dispositiu. Un **disc censurat** és un disc que apareix al dataset però no té cap report en què consti que falla. Es poden donar dos casos: que el dispositiu es mantingui fins a l'última data registrada del dataset o que desaparegui abans sense cap report en què falli. Ho diferenciem del cas que anomenem **absència**, quan un disc concret té dies específics sense report però després hi torna a aparèixer; una absència no fa que el disc sigui censurat.

| Dades | |
| --- | --- |
| Dies al panel | 546 (1-1-2025 – 30-6-2026) |
| Discs diferents | 372.456 |
| Discs actius alhora | de 305.000 a 355.000 |
| Fallades | 6.861 |

Representem gràficament, per setmana, les fallades, les pujades d'algun comptador d'error i els discs que surten del dataset sense fallar (censurats).

![Fallades, pujades de comptadors i discs que surten sense fallar, per setmana](img/d1.webp)

### Dia de la setmana

Visualitzem també les tres quantitats anteriors per dia de la setmana.

![Les mateixes quantitats per dia de la setmana](img/d2.webp)

Com hem observat als gràfics anteriors, hi ha un període en què el nombre de fallades disminueix. Coincideix amb les festivitats anglosaxones, entre el Dia d'Acció de Gràcies i Nadal. Després, el nombre de fallades torna a un nivell similar al d'abans d'aquest fenomen. Suposem que aquestes festivitats influeixen en el nombre de treballadors presents, ja que els discs continuen pujant els seus comptadors d'error, com veiem al segon gràfic.

### Dies d'absència

Comptem les absències dels discs als 30 dies anteriors i comparem els discs que fallen, mirant els 30 dies abans de la seva fallada, amb tot el parc de discs, mirant només els dimecres. No incloem la caiguda general de reporting del 12-5-2025, quan va faltar el 22 % del parc.

![Absències dels discs que fallen i de tot el parc](img/d3.webp)

Observem la taxa de fallades a 7, 30 i 60 dies, només els dimecres del període d'entrenament (del 5-2 al 5-11-2025). També comptem quantes fallades tenim de menys respecte de les esperades quan la finestra arriba a les festes.

### Conclusions

Hem observat que durant el període de festes es registren un 57 % menys de fallades, tot i que les pujades dels comptadors d'error no baixen, i que després de les festes el ritme torna a la normalitat. També observem menys fallades els diumenges i els dilluns. Dels discs que fallen, el 29,7 % han tingut alguna absència als 30 dies anteriors, contra l'1,1 % dels discs del parc en un dimecres qualsevol. A les etiquetes que generem per comptabilitzar les fallades, a 60 dies en falten unes 1.000 a les últimes dates d'entrenament. Amb tot això, decidim tallar les etiquetes del conjunt d'entrenament el 16-11-2025 i incloem les absències com a variable addicional: el nombre de dies sense report dels 30 anteriors, que val 0 si el disc no n'ha tingut cap.

## Corba d'aprenentatge

El conjunt d'entrenament té gairebé 13 milions de files i només un 0,1 % de fallades. Per reduir el cost computacional d'entrenar amb totes aquestes dades, fem una corba d'aprenentatge per veure si els models retenen la mateixa informació amb menys dades. Deixem tots els discs que fallen i totes les dates, però canviem la proporció de discs negatius (sense fallada) amb què entrenem els models: 1, 2, 5, 15, 30, 50 i 100 %.

Per fer aquesta anàlisi fixem els hiperparàmetres del gradient boosting i de la regressió logística. Després els avaluem amb validació creuada per grups amb 3 folds: cada grup inclou un mateix dispositiu amb totes les seves entrades, és a dir, un mateix dispositiu no estarà mai en dos grups diferents. Avaluem mesurant el percentatge de fallades detectades entre l'1 % de discs amb més risc de fallada. Per tant, el que demanem als models és que ordenin bé els discs segons el risc.

Mostrem els resultats de l'script de la corba d'aprenentatge. Al gràfic, el recall que obtenim amb l'1 % d'alertes contra el percentatge de discs sans amb què entrenem els models, en escala logarítmica per visualitzar-ho millor. L'ombra mostra la desviació estàndard entre els 3 folds de cada percentatge. El model prediu la probabilitat de fallar en cada interval de dies (de 0 a 7, de 7 a 30 i de 30 a 60), i després en podem obtenir la probabilitat acumulada; per això hi ha un panell per interval, i un quart amb la fallada en 30 dies com a comprovació.

![Corba d’aprenentatge per interval](img/d4.webp)

Veiem que el gradient boosting aprofita millor la informació: el guany és molt més gran de l'1 al 15 % (entre 3 i 4 punts) que del 15 al 100 % (menys d'un punt a les tres franges, dins de la desviació entre folds). La regressió logística gairebé no guanya res, i en alguns casos fins i tot perd. Per tant, triem entrenar amb el 15 %, ja que els models retenen prou bé la informació sense comprometre el temps d'entrenament. La regressió logística amb el 100 % no cabia a la memòria en tres dels quatre objectius, per això hi ha caselles buides.

### Conclusions

Concloem que el 15 % de discs negatius és una xifra raonable: no comprometem gaire informació del model i l'entrenament és entre 6 i 9 vegades més ràpid. Com que el model veu menys negatius dels que hi ha en realitat, corregim les probabilitats amb la proporció de mostreig.

## Validació creuada

En aquest notebook mostrem com separem les dades per avaluar els models i justifiquem la partició que fem servir per a la validació creuada.

Separem l'entrenament del test amb almenys 63 dies, més que l'horitzó més llarg (60 dies), perquè les etiquetes $y_t$ de l'entrenament no vegin fallades del futur (i, de passada, ens traiem de sobre l'efecte de les festes). Dins de l'entrenament, agrupem les files d'un mateix dispositiu en un mateix grup per evitar una altra fuita entre entrenament i validació: si el model veu files d'un disc durant l'entrenament, en pot retenir informació que no ens interessa i, a la validació, els resultats sortirien inflats perquè ja hauria observat aquell dispositiu i el seu estat.

També provem altres maneres de fer la partició amb un random forest i, finalment, fem la validació creuada i avaluem amb el test els models finals. Les execucions principals dels models són scripts externs, i el notebook només llegeix les sortides d'aquests scripts, executats prèviament.

Visualitzem breument la partició de les dades en una línia temporal.

![Partició temporal de les dades](img/d5.webp)

Definim la variable objectiu $y_t$ com una variable binària, on $L$ és la data de referència de la fila:

- $y_t = 1$ si el disc falla dins de l'interval $(L, L+t]$;
- $y_t = 0$ si el disc arriba viu a $L+t$;
- $y_t$ és desconeguda (nul·la) si el disc desapareix del dataset abans de $L+t$ sense fallar
o, a l'entrenament, si $L+t$ passa del 16-11-2025.

Les franges $(a, b]$ funcionen igual, però només tenen etiqueta si el disc ha arribat viu a $L+a$. Per exemple, la franja de 7 a 30 dies només té etiqueta si el disc segueix viu a $L+7$.

Provem altres mètodes de validació per comprovar si hi ha fuites de dades a l'entrenament. Entrenem el mateix random forest, amb les mateixes dades i el mateix objectiu (fallar en 30 dies), i el validem de quatre maneres:

- **K-fold per fila:** les files d'un mateix disc poden caure a entrenament i a validació.
- **OOB** (out-of-bag): la validació interna del random forest, que té el mateix problema.
- **GroupKFold per disc:** la nostra.
- **Test temporal:** entrenat amb el 2025 i avaluat amb el 2026.

![Comparació dels quatre mètodes de validació](img/d6.webp)

### Conclusions

Les altres maneres de validar donen resultats molt semblants: barrejar files d'un mateix disc infla la xifra només 1 punt, però validem per disc perquè és l'única partició que imita discs que el model no ha vist mai.

A la validació creuada i al test, els models queden ordenats igual. Amb aquests resultats no podem dir que el gradient boosting sigui millor que el random forest, però sí que tots dos són millors que la regressió logística. Al test detectem més fallades perquè hi ha més fallades «brutes», de discs que ja tenien algun comptador d'error pujat a la data de referència (a 30 dies, el 76 % de les fallades del test contra el 69 % de l'entrenament), i aquestes són més fàcils de detectar. Per tant, és un resultat esperat.

## Fine-tuning i selecció de models

En aquest notebook fem una cerca d'hiperparàmetres per als diferents models que comparem: gradient boosting, regressió logística i random forest. Cada configuració s'avalua amb la validació creuada per disc del notebook 03, i triem la més simple que queda a menys d'una desviació estàndard de la millor.

Comparem els models amb regles de referència (baseline), cosa que ens serveix per determinar el guany dels models respecte d'una regla simple i quantificar quanta informació recullen els models més enllà d'aquesta regla. Determinem també com de sensibles són els diferents models a les variacions dels hiperparàmetres en el nostre cas particular. Finalment, comparem dues maneres de predir: un model per a cada horitzó (7, 30 i 60 dies) o un model per a cada franja (0–7, 7–30 i 30–60 dies) combinats en una probabilitat acumulada.

Provem els models i els comparem amb tres regles fixes, sense aprenentatge. **R1** compta quants dels cinc comptadors d'error (SMART 5, 187, 188, 197 i 198) són més grans que 0: segons els articles de Backblaze, són els comptadors que fan servir per vigilar els discs durs. **R2** i **R3** són regles nostres, més arbitràries: R2 compta quants d'aquests comptadors han pujat els últims 7 dies, i R3 suma el logaritme dels cinc comptadors. Hi afegim també la taxa de fallada per model i edat del disc, que no mira cap SMART.

La millor regla és R2; R1 i R3 detecten menys fallades i no aporten res significatiu respecte de R2. Tot i així, els models milloren R2 entre 8 i 15 punts. La regla R2 és bona en part perquè Backblaze decideix que un disc ha fallat mirant, en part, aquests mateixos comptadors, que també són variables dels models.

![Detecció de les regles de referència](img/d7.webp)

**Gradient boosting.** Provem 12 configuracions diferents: taxa d'aprenentatge (0,05 o 0,1), profunditat i mida mínima de la fulla (500, 2000 o 5000 files). Concloem que el gradient boosting no és gaire sensible a la variació dels hiperparàmetres: de la millor a la pitjor configuració hi ha només 1–2 punts, el mateix ordre que la variació entre folds. Per tant, triem la configuració més simple: profunditat 3, amb una taxa d'aprenentatge de 0,05 o 0,1 i una fulla de 500 o 2000 files segons la franja.

**Regressió logística.** Variem la regularització C (en escala logarítmica) amb penalització L2 i L1. Amb C = 0,001 el model està massa regularitzat i perd fins a 3 punts; de C = 0,01 a 10 el resultat és el mateix. Triem L2 amb C = 0,01: és el valor més regularitzat que no perd recall, i L2 compensa més que L1 perquè detecta més fallades i s'entrena molt més ràpid.

**Random forest.** Variem la mida mínima de la fulla: 100 o 1000 files. És el model al qual més afecta la variació dels hiperparàmetres: amb fulles de 100 files detecta entre 4 i 6 punts més que amb fulles de 1000. Amb fulles de 1000 els arbres són massa grollers i el model no aprofita tota la informació (subajust). Per tant, triem fulles de 100 files.

La tria d'hiperparàmetres no és on es guanya o es perd: la diferència entre tipus de model (el gradient boosting treu entre 4,5 i 6 punts a la logística) és més gran que qualsevol canvi dins de la graella, excepte la mida de la fulla del random forest.

Ara entrenem models formulant l'objectiu d'una altra manera. Fins ara hem entrenat un model per separat per a la probabilitat de fallar en menys de $t$ dies ($y_7$, $y_{30}$ i $y_{60}$, formulació a). Ara entrenem un model per a cada franja, de 0 a 7, de 7 a 30 i de 30 a 60 dies, que diu si el disc falla dins de la franja sabent que ha arribat viu al seu inici, i combinem les tres franges en la probabilitat acumulada $1 - \prod_k (1 - h_k)$ (formulació b1).

Ho fem perquè, si entrenem models per separat per a cada horitzó, no podem garantir que les probabilitats siguin creixents amb el nombre de dies: un disc podria tenir més probabilitat de fallar en 7 dies que en 30. Amb la formulació per franges ens traiem aquest problema de sobre, cosa que facilita la interpretació del resultat.

Observem que amb la formulació a el 14,5 % dels discs tenen alguna probabilitat acumulada que baixa en allargar l'horitzó amb el gradient boosting, i el 3,8 % amb la logística; amb les franges, cap. A més, no perdem res: el gradient boosting guanya mig punt a 30 i 60 dies, una diferència petita, dins de la variació entre folds.

### Conclusions

El gradient boosting i el random forest són els millors models, amb resultats pràcticament iguals, i milloren la regla R2 entre 13 i 15 punts. Triem el gradient boosting perquè té un PR-AUC una mica més alt i s'entrena més ràpid. La tria d'hiperparàmetres gairebé no afecta aquesta decisió, excepte la mida de la fulla del random forest. La formulació alternativa per franges és millor per interpretar els resultats, perquè la probabilitat acumulada no baixa mai, i dona resultats iguals o lleugerament millors.

## Resultats al test

En aquest notebook avaluem els models finals al conjunt de test. Els models s'entrenen un sol cop amb totes les dates d'entrenament i la configuració triada al notebook 04, i s'avaluen un sol cop al test.

Seguim una escala de complexitat: la regla R2 (sense aprenentatge), la regressió logística, el random forest i el gradient boosting. Mesurem el percentatge de fallades detectades amb l'1 % d'alertes cada dimecres i calculem intervals de confiança al 95 % amb bootstrap per disc: remostregem discs sencers, amb totes les seves files, per evitar arrosegar correlació entre les files d'un mateix disc. Els models fan servir la formulació per franges.

| Fallades detectades amb l’1 % d’alertes | 7 dies | 30 dies | 60 dies |
| --- | --- | --- | --- |
| Regla R2 | 50 % | 45 % | 40 % |
| Regressió logística | 62 % | 57 % | 51 % |
| Random forest | 67 % | 61 % | 55 % |
| Gradient boosting | 65 % | 62 % | 56 % |

No farem servir la precisió ja que no reflecta bé el rendiment del model, fallen molts pocs discs en total al conjunt de dades (del 0,03 % al 0,25 % segons l'horitzó).

Fem intervals de confiança per a la diferència en el recall dels models dos a dos, per veure quant guanyem passant d'un model a l'altre aproximadament, i verificar mitjançant test d'hipòtesi si hi ha diferència significativa entre tots dos, és a dir, comprovem si el 0 pertany al interval.

El gradient boosting supera la regla R2 entre 16 i 17 punts i la regressió logística entre 3 i 5 punts, amb intervals lluny del 0. Amb el random forest empata a 30 i 60 dies; a 7 dies el random forest detecta 1,5 punts més, amb un interval que gairebé toca el 0. En canvi, el gradient boosting té un PR-AUC més alt que el random forest als tres horitzons (de 1,6 a 3,6 punts), és a dir, ordena millor la llista sencera.

### Conclusions

Al test, cada pas de l'escala de complexitat millora la detecció fins als arbres: la regressió logística supera la regla R2 i els arbres superen la logística, però el random forest i el gradient boosting queden pràcticament empatats. Amb l'1 % d'alertes cada dimecres (unes 3.400 revisions), el gradient boosting detecta el 65 %, el 62 % i el 56 % de les fallades a 7, 30 i 60 dies, 16–17 punts més que la regla R2. Els resultats es mantenen sense les dates de després de festes; amb els discs nous la detecció és més baixa i incerta, però el gradient boosting continua per sobre de la regla. Aquestes xifres s'han de llegir amb la reserva que Backblaze decideix les fallades mirant en part els mateixos comptadors SMART que fan servir els models.

## D'on ve el senyal

Backblaze decideix que un disc ha fallat en part mirant cinc comptadors d'error SMART (5, 187, 188, 197 i 198), que també són variables dels nostres models. En aquest notebook mirem quina part del que fa el model és aquesta mateixa regla i quina part és anticipació real.

Ho fem de tres maneres. Primer, afegim les variables al model per grups i mirem quant millora amb cada grup. Després, separem els discs «nets» (tots els comptadors a 0) dels «bruts» o marcats (algun comptador més gran que 0) i mirem si el model troba fallades entre els nets. Finalment, mostrem un arbre de decisió poc profund per veure de manera llegible què fa el model amb els comptadors i sense.

**Escala de variables.** Entrenem el gradient boosting i la regressió logística afegint les variables per grups: primer el model, la capacitat i l'edat del disc; després els altres SMART que no són d'error; després les absències; després el valor dels cinc comptadors d'error, i finalment els seus canvis en 1, 7 i 30 dies. Ho avaluem amb la validació creuada per disc de l'entrenament. Les línies discontínues són dues referències sense aprenentatge: la taxa de fallada per model i edat i la regla R2.

![Detecció en afegir cada grup de variables](img/d8.webp)

Afegir els comptadors d'error fa pujar la detecció amb l'1 % entre 28 i 34 punts; tota la resta de variables, a sobre dels comptadors, només n'afegeix entre 1 i 3. A més, el model amb només els comptadors ja supera la regla R2 en 11–13 punts: llegeix millor la mateixa informació.

**Discs nets i bruts.** A cada data de test, separem els discs en tres grups segons els cinc comptadors: **bruts** (algun comptador més gran que 0), **nets amb absents** (cap més gran que 0, però el fabricant no reporta algun comptador) i **nets estrictes** (els cinc reportats i a 0). Als nets estrictes la regla de Backblaze no pot dir res: si el model hi troba fallades millor que l'atzar, és anticipació real.

El gràfic mostra quantes fallades es detecten si l'operador revisa l'1 % dels discs de cada grup amb més risc, com si tingués un pressupost separat per a cada grup. Una ordenació a l'atzar en detectaria l'1 %.

![Detecció entre discs nets i bruts](img/d9.webp)

Entre els discs nets estrictes, el gradient boosting detecta el 7–8 % de les fallades i el random forest el 8–12 %, contra l'1,1–1,4 % de la taxa per model i edat, que aquí és com l'atzar. Hi ha anticipació real, però petita. Amb el pressupost global de l'1 % de tot el parc, però, el model no avisa mai cap disc net estricte: tota la llista d'alertes l'ocupen discs bruts.

**Arbre de decisió.** Un arbre poc profund entrenat amb totes les variables i un altre sense els cinc comptadors d'error. Amb els comptadors, les primeres particions són comptadors; sense, l'arbre ha de fer servir altres senyals, molt més febles.

![Arbre amb totes les variables](img/d10.webp)

![Arbre sense els cinc comptadors d’error](img/d11.webp)

### Conclusions

Els models aprenen sobretot la regla de Backblaze: els cinc comptadors d'error aporten gairebé tot el senyal, i aquest senyal es manté a 30 i 60 dies, així que els comptadors avisen amb setmanes de marge. Tot i així, els models aporten més que una regla simple, perquè llegeixen millor els mateixos comptadors (valors, canvis i combinacions). Els comptadors no ho expliquen tot: hi ha fallades de discs nets que el model gairebé no troba, i on hi troba alguna cosa l'anticipació és petita i només es podria aprofitar amb un pressupost separat per a aquests discs.

## Interpretabilitat

En aquest notebook mirem quines variables fa servir el model final (el gradient boosting per franges) per decidir quins discs tenen més risc. Agrupem les variables igual que al notebook del senyal: model i edat, altres SMART, absències, valor dels cinc comptadors d'error i canvis d'aquests comptadors.

Fem servir dues tècniques. La **permutació** barreja les variables d'un grup i mira quant baixa la detecció amb l'1 % d'alertes: si baixa molt, el model depèn d'aquell grup. **SHAP** reparteix la predicció de cada disc entre les variables, de manera que podem veure d'on surt el risc de cada alerta. Tot es calcula al test.

**Permutació per grups.** Per a cada franja, barregem totes les variables d'un grup alhora i mirem quant baixa la detecció amb l'1 % d'alertes i el PR-AUC respecte del model sense tocar. Ho repetim 5 vegades i mostrem la mitjana.

![Caiguda de la detecció en barrejar cada grup](img/d12.webp)

La detecció cau sobretot quan barregem els comptadors, tant el valor com els canvis (entre 15 i 26 punts cadascun); la resta de grups costen entre 1 i 9 punts. El grup que més pesa després dels comptadors és el model i l'edat del disc.

**SHAP.** La llibreria `shap` no llegeix bé els arbres del gradient boosting d'scikit-learn quan hi ha variables categòriques (model i fabricant), així que convertim cada arbre al format genèric de `shap` i comprovem que, per a cada disc, les aportacions sumen la predicció. Ho calculem sobre una mostra de discs del test i sobre totes les alertes.

El gràfic mostra quina part de l'aportació total ve de cada grup, a la esquerra sobre tot el test i a la dreta només sobre els discs que fallen.

![Aportació de cada grup segons SHAP](img/d13.webp)

Entre els discs que fallen, els comptadors (valor i canvis) fan entre el 69 % i el 74 % de l'aportació. Sobre tot el test, en canvi, pesa més el model i l'edat: fixen el risc de base de cada disc, però gairebé no decideixen qui rep una alerta.

**D'on surt el risc de les alertes.** Per a cada alerta, separem la pujada del risc respecte de la mitjana en la part que ve dels comptadors i la part que ve de la resta. Les alertes «netes» són les que no tenen cap comptador més gran que 0.

A les alertes, entre el 75 % i el 88 % de la pujada del risc ve dels comptadors. Les alertes netes són poques (el 18 % a 0–7 dies i gairebé cap a 30–60) i en aquestes el risc ve sobretot del model, l'edat i les absències.

**Variables principals.** Les 15 variables amb més aportació a cada franja (el color indica el grup).

![Les 15 variables amb més aportació a cada franja](img/d14.webp)

Sobre tot el test, la variable amb més aportació és el model del disc, que fixa el risc de base. Després venen els sectors pendents (`smart_197_raw`), la taxa d'errors de lectura (`smart_1_raw`) i els sectors reassignats (`smart_5_raw`).

**Quatre alertes reals.** Expliquem quatre alertes del test a la franja 7–30 dies: (1) una fallada amb comptadors, (2) la fallada neta detectada amb més risc, (3) el fals positiu amb més risc i (4) el fals positiu net amb més risc. Cada barra és el que aporta una variable al risc del disc, partint del risc mitjà.

![Alerta 1](img/d15.webp)

![Alerta 2](img/d16.webp)

![Alerta 3](img/d17.webp)

![Alerta 4](img/d18.webp)

### Conclusions

El model final depèn sobretot dels cinc comptadors d'error: barrejar-los fa caure molt la detecció i, a les alertes, la major part del risc ve d'aquests comptadors. És a dir, el model anticipa en bona part la decisió de retirada de Backblaze, que es basa en aquests mateixos comptadors. A 60 dies els comptadors pesen igual, però canvia quina part: pesa més el valor acumulat i menys els canvis recents, i les absències deixen de comptar, perquè avisen d'una fallada imminent. El model i l'edat del disc són la segona font d'informació. Com que les variables d'un mateix grup estan correlacionades, les conclusions es donen per grups i no per variables soles.

## Aplicació: pressupost d'alertes i estalvi

En aquest notebook simulem com es faria servir el model en un centre de dades. Cada dimecres l'operador rep la llista dels discs amb més risc i en revisa una part fixa, el pressupost (un percentatge del parc). La pregunta és quants discs val la pena revisar cada setmana.

Primer mirem quantes fallades es detecten segons el pressupost. Després hi posem costos: revisar o substituir un disc costa 1 i una fallada no avisada costa ρ (provem ρ = 5, 20 i 100). Amb això triem el pressupost que estalvia més i el comparem amb una regla més simple: avisar els discs amb probabilitat més gran que 1/ρ, que és quan actuar surt a compte.

Ho fem al test amb el gradient boosting per franges i, com a referència, el random forest, la regressió logística i les regles R2 i R3.

**Corba de pressupost.** Percentatge de fallades detectades segons el percentatge de discs avisats cada setmana, del 0,01 % al 10 %.

![Fallades detectades a 30 dies segons el pressupost](img/d19.webp)

Amb l'1 % d'alertes el gradient boosting detecta unes dues terceres parts de les fallades a 7 dies, però la precisió és baixa: la majoria de discs avisats no fallen. Amb el 0,1 % la precisió puja molt però es detecten moltes menys fallades. Per decidir on posar-se cal saber quant costa cada error.

**Cost.** Revisar un disc avisat costa 1 i una fallada a 30 dies que no s'ha avisat costa ρ. Mesurem l'estalvi relatiu: 0 vol dir no avisar ningú, 1 vol dir avisar totes les fallades sense cap falsa alarma, i un valor negatiu vol dir que les falses alarmes costen més del que s'estalvia.

$$\text{estalvi relatiu} = \frac{(\rho - 1)\,TP - FP}{(\rho - 1)\,F}$$

Triem el pressupost que estalvia més a la validació creuada de l'entrenament i l'apliquem tal qual al test. També provem la regla p > 1/ρ, que no fixa el pressupost: avisa tots els discs on la probabilitat calibrada diu que actuar surt a compte.

![Estalvi relatiu segons el pressupost](img/d20.webp)

### Conclusions

El pressupost que convé depèn del cost d'una fallada. Si una fallada costa 5 vegades una revisió, només val la pena revisar el 0,06 % de discs amb més risc i s'estalvia poc (un 9 % del màxim); si costa 20 vegades, el 0,3 % (un 32 %), i si costa 100 vegades, el 2 % (un 53 %). A tots els casos el gradient boosting estalvia clarament més que la regla R2 amb el mateix pressupost (de 10 a 24 punts més). La regla p > 1/ρ dona el mateix estalvi o una mica més sense haver de triar el pressupost, així que les probabilitats del model es poden fer servir directament per decidir quins discs revisar. L'1 % d'alertes que fem servir per comparar models és, doncs, una convenció: el pressupost real s'ha de triar segons el cost.

## Supervivència per grup de risc

Una de les preguntes era si podem donar l'esperança de vida d'un disc. Per a un disc sol no ho podem fer bé, però sí per a grups de discs amb un risc semblant. En aquest notebook agafem la primera data de test (7-1-2026), ordenem tots els discs pel risc que dona el gradient boosting i els separem en quatre grups: el 0,1 % amb més risc, del 0,1 % a l'1 %, de l'1 % al 10 % i la resta.

Per a cada grup calculem la corba de supervivència amb Kaplan-Meier fins al 30-6-2026 (174 dies). Kaplan-Meier té en compte els discs censurats: un disc que surt de les dades sense fallar compta com a viu fins a l'últim dia que el veiem, i a partir d'aquí deixa de comptar.

![Supervivència observada per grup de risc](img/d21.webp)

Els grups queden molt separats. Del 0,1 % amb més risc (340 discs), als 60 dies només en segueixen vius el 61 % i als 174 dies, el 31 %. Del grup del 0,1 % a l'1 % en segueixen vius el 78 % al final, de l'1 % al 10 %, el 98 %, i de la resta, pràcticament tots. És a dir, el model no ens diu quan fallarà un disc concret, però sí que separa grups amb esperances de vida molt diferents.

### Conclusions

No podem donar l'esperança de vida d'un disc sol, però sí la d'un grup de risc: el gradient boosting separa molt bé els discs que fallaran aviat dels que no. Les probabilitats del model, en canvi, sobreestimen el risc al test, sobretot als grups de més risc i al gener (vegeu el notebook 10, de calibratge), així que per a l'aplicació és més útil l'ordre dels discs que el valor exacte de la probabilitat. Per donar una esperança de vida per disc caldria un model de supervivència (com Cox o un survival forest), que deixem com a treball futur.

## Calibratge

Fins ara hem mirat si el model ordena bé els discs. En aquest notebook mirem si les probabilitats també són correctes: si el model diu que un grup de discs té un 5 % de risc, n'haurien de fallar aproximadament el 5 %. Ho resumim amb la ràtio entre les fallades previstes (la suma de les probabilitats) i les observades: si és 1, el model està ben calibrat; si és més gran que 1, sobreestima el risc.

Primer comparem el calibratge a la validació creuada i al test. Després provem de corregir les probabilitats amb dos tipus de calibradors, sense avaluar mai a les dates amb què s'ajusten.

A la validació creuada el model està gairebé calibrat (ràtio entre 1,05 i 1,15), però al test preveu massa fallades: el gradient boosting en preveu 1,8, 1,4 i 1,25 vegades les observades a 7, 30 i 60 dies, i la regressió logística encara més. L'excés és més gran al gener–febrer que al març–abril.

Es mouen les dues taxes. La prevista puja de manera contínua, perquè els discs envelleixen i n'hi ha més amb comptadors d'error. L'observada baixa de gener a març de 2026 i torna a pujar a l'abril, quan el model torna a estar gairebé calibrat. És a dir, la taxa de fallades canvia amb el temps (deriva), i fins i tot canvia dins del mateix test. L'excés afecta tots els models de disc i també els discs nous, així que no l'explica cap grup concret.

**Calibradors.** Provem dues maneres de corregir les probabilitats i les avaluem a les 9 dates de març–abril de 2026, que no fem servir per ajustar res:

- **Calibrador de l'entrenament** (`dev_*`): s'ajusta amb les prediccions de la validació
creuada de 2025. No fa servir cap dada del test.
- **Recalibratge temporal** (`tmp_*`): s'ajusta amb les dates de gener–febrer de 2026, com si
actualitzéssim el model amb dades recents.

Per a cada tipus provem una correcció només del nivell (`int`), una regressió logística sobre el logit de la probabilitat (Platt, `platt`) i una regressió isotònica (`iso`). Per a la formulació per franges calibrem cada franja i refem la probabilitat acumulada.

Amb el gradient boosting per franges (b1), tots els calibradors milloren la log loss. Amb la formulació a, en canvi, el recalibratge temporal no millora a 30 i 60 dies. El calibrador de l'entrenament acosta els punts a la diagonal de fiabilitat, però no del tot, mentre que el recalibratge temporal se'n passa i queda per sobre, perquè el nivell de gener–febrer no és el de març–abril.

### Conclusions

Sí que es pot predir una probabilitat, però al test el model sobreestima el risc perquè la taxa de fallades del 2026 és diferent de la del 2025 i canvia d'un mes a l'altre. Triem el calibrador de Platt ajustat a l'entrenament: no fa servir cap dada del test, millora la log loss a tots els horitzons i no sobrecorregeix, tot i que deixa un excés d'entre un 10 % i un 40 % a març–abril. El recalibratge amb dades recents no funciona bé amb tan poques dates. Aquestes probabilitats calibrades són les que fem servir a l'aplicació i a Kaplan-Meier. Per a l'aplicació, però, el que importa és l'ordre dels discs, i el calibratge no el canvia. En producció caldria vigilar la ràtio cada setmana i reentrenar el model quan s'allunyi d'1.
