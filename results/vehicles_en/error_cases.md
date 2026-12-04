# Error cases

Overall eval run: abstract and description passages of all 640 patents, no filters.
Hybrid-ft misses: the 3 largest hybrid-ft target ranks.
Dense-ft regressions: the 2 largest rank increases over dense-base, ties broken by reciprocal-rank loss, then doc number.

## 1. hybrid-ft miss: 20240286439

Query (first claim item, headless=True): wherein the 100 parts of the at least one diene-based rubber of the rubber layer includes a majority by weight of polybutadiene, polyisoprene, natural rubber, or mixtures thereof, and no more than 10 parts in total of EPDM, butyl rubber, halogenated butyl rubber, or nitrile rubber. wherein the at le

Target: Tire With RFID Surrounded By A Rubber Layer And Related Methods

Target abstract: Disclosed herein is a tire having an electronic communication module including a radio device where the radio device is surrounded by a rubber layer having a specified T50 cure time at 160° C. Also di

| bm25 | dense-base | hybrid-base | dense-ft | hybrid-ft |
|---|---|---|---|---|
| 3 | 49 | 19 | 48 | 19 |

Top 3 retrieved by hybrid-ft:

1. 20250108667 TIRE WITH SEALANT AND TIRE PUNCTURE SENSOR SYSTEM [description: para 73] Rubber compositions mentioned herein may comprise one or more rubbers chosen from natural rubber, synthetic polyisoprene, polybutadiene rubber, and styrene butadiene rubber. Such rubbers may be functi
2. 20250010663 Tire Tread Rubber Composition [description: para 3] In a second embodiment, a tire tread rubber composition is disclosed. The composition comprises: (a) 100 parts of an elastomer component comprising: (i) at least 50 parts of one or more styrene-butadi
3. 20250042201 NON-PNEUMATIC TIRE [description: para 29] In still another embodiment, the rubber composition may comprise one or more rubbers or elastomers, such as one or more of natural rubber, synthetic polyisoprene, polybutadiene rubber, and styrene but

## 2. hybrid-ft miss: 20250100329

Query (first claim item, headless=True): forming a first elastomer component; forming a second elastomer component; and moving the first elastomer component relative to the second elastomer component to generate friction that melts contacting portions of the first elastomer component and the second elastomer component so as to combine the 

Target: POLYURETHANE GAUGE WHEEL TIRE

Target abstract: A disclosed example embodiment of a gauge wheel tire includes a first polyurethane sidewall portion, a second polyurethane sidewall portion, a polyurethane ground-engaging portion, and a polyurethane 

| bm25 | dense-base | hybrid-base | dense-ft | hybrid-ft |
|---|---|---|---|---|
| 6 | 24 | 6 | 20 | 7 |

Top 3 retrieved by hybrid-ft:

1. 20250050683 NON-PNEUMATIC TIRE [description: para 26] In still another embodiment, the intermediate portion comprises a radially outer sub-portion and a radially inner-sub portion, wherein radially outer sub-portion is provided between the crossing porti
2. 20250108668 TIRE WITH ATTACHED COMPONENT AND SENSOR CONTAINER ASSEMBLY [description: para 22] In still another embodiment, an elastomer composition comprises and/or is based on a thermoplastic elastomer, such as a thermoplastic polyester elastomer. Optionally, one or more of the attachment sur
3. 20240326516 NON-PNEUMATIC TIRE WITH Y-SHAPED SPOKE STRUCTURE [description: para 36] Next, an elastomer material1018can be positioned on top of the first outer foot214, the inner foot218, and the first sloped surface1014of the bottom wall1010. The elastomer material1018can form the fi

## 3. hybrid-ft miss: 20240181809

Query (first claim item, headless=True): an axle extending along an axis; a hub shell rotatably mounted on the axle by a first bearing; a free hub rotatably mounted on the axle by a second bearing; and a ratchet mechanism releasably coupling the free hub to the hub shell to transmit torque from the free hub to the hub, the ratchet mechanis

Target: BICYCLE DRIVE ASSEMBLY

Target abstract: A bicycle drive assembly may include an axle, a hub shell rotatably mounted on the axle by a first bearing, a free hub rotatably mounted on the axle by a second bearing, and a ratchet mechanism releas

| bm25 | dense-base | hybrid-base | dense-ft | hybrid-ft |
|---|---|---|---|---|
| 3 | 3 | 3 | 3 | 3 |

Top 3 retrieved by hybrid-ft:

1. 20240181807 BICYCLE DRIVE ASSEMBLY [abstract: abstract] BICYCLE DRIVE ASSEMBLY. A bicycle drive assembly may include an axle, a hub shell rotatably mounted on the axle by a first bearing, a free hub rotatably mounted on the axle by a second bearing, and a 
2. 20240181808 BICYCLE DRIVE ASSEMBLY [abstract: abstract] BICYCLE DRIVE ASSEMBLY. A bicycle drive assembly may include an axle, a hub shell rotatably mounted on the axle by a first bearing, a free hub rotatably mounted on the axle by a second bearing, and a 
3. 20240181809 BICYCLE DRIVE ASSEMBLY [abstract: abstract] BICYCLE DRIVE ASSEMBLY. A bicycle drive assembly may include an axle, a hub shell rotatably mounted on the axle by a first bearing, a free hub rotatably mounted on the axle by a second bearing, and a 

## 4. dense-ft regression vs dense-base: 20240217271

Query (first claim item, headless=True): forming a first elastomer component comprising at least a ground-engaging portion of the gauge wheel tire, the ground-engaging portion being adapted to contact a ground surface as the gauge wheel tire rotates about an axis of rotation; forming a second elastomer component comprising at least an axia

Target: POLYURETHANE GAUGE WHEEL TIRE

Target abstract: A disclosed example embodiment of a gauge wheel tire includes a first polyurethane sidewall portion, a second polyurethane sidewall portion, a polyurethane ground-engaging portion, and a polyurethane 

| bm25 | dense-base | hybrid-base | dense-ft | hybrid-ft |
|---|---|---|---|---|
| 1 | 1 | 1 | 2 | 1 |

Top 3 retrieved by dense-ft:

1. 20250050683 NON-PNEUMATIC TIRE [description: para 1] In accordance with the first aspect, the non-pneumatic tire comprises a circumferential tread portion and a supporting structure comprising a circumferential hub portion and a plurality of supporting 
2. 20240217271 POLYURETHANE GAUGE WHEEL TIRE [description: para 15] Other elastomeric material families may additionally or alternatively be used to construct one or more of the individual pieces of the final gauge wheel tire assembly202a,202b. Example of such familie
3. 20250100329 POLYURETHANE GAUGE WHEEL TIRE [description: para 15] Other elastomeric material families may additionally or alternatively be used to construct one or more of the individual pieces of the final gauge wheel tire assembly202a,202b. Example of such familie

## 5. dense-ft regression vs dense-base: 20240270016

Query (first claim item, headless=False): A two-piece molded wheel comprising a spoke section and a barrel section, wherein the spoke section and the barrel section have complementary mating surfaces joined at a drop center of the wheel, wherein a thickness of the mating surface of the barrel section is less than a thickness of the a portio

Target: TWO PIECE WHEEL

Target abstract: A two-piece wheel may have a first section and a second section. The wheel has areas of varying diameter across its width, and the first second and the second section are joined at the area of the whe

| bm25 | dense-base | hybrid-base | dense-ft | hybrid-ft |
|---|---|---|---|---|
| 2 | 1 | 1 | 2 | 2 |

Top 3 retrieved by dense-ft:

1. 20240066917 COMPOSITE WHEEL WITH BEAD HUMP HAVING TIRE LOCK GEOMETRY [description: para 12] The spoke section20is the portion of the wheel farthest from the automobile. The spoke section20also has a mating surface80which is in contact with the barrel surface's mating surface110when the wheel
2. 20240270016 TWO PIECE WHEEL [abstract: abstract] TWO PIECE WHEEL. A two-piece wheel may have a first section and a second section. The wheel has areas of varying diameter across its width, and the first second and the second section are joined at th
3. 20240149612 ADAPTIVE WHEEL ASSEMBLY WITH INTERCHANGEABLE DECORATIVE FACES [description: para 4] As used herein, the term “wheel” refers to a barrel having a center hub and at least one rim associated with it on which is mounted a tire, typically a pneumatic tire. Details concerning the associati
