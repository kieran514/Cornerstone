# Community map tiles

Each contributor has one folder here, named after their GitHub account, holding only `.cbin` tiles.

**To add a street, follow [Add Your Street to the Map](../README.md#add-your-street-to-the-map).** It covers setup, private places, mapping, and checking your tiles.

Every Pull Request is checked by the validator on `main`:

- the exact `CS2B` layout, `32/128/384` sizes, and no hidden bytes
- real camera rotations, cameras within 500 m of the cell, and corners within 250 m of the cameras
- a file name (`<S2 cell>.<name>.cbin`) that matches the tile's real location
- at most 5 MB a tile and 100 MB a Pull Request
- no name that is already live, so use a new `TAG` for every recording

A maintainer reviews it. After the merge, the tiles go live on their own.

## Mapillary sources

Tiles made from open street photos are named after their source: `*.mly_*.cbin` ([Mapillary](https://www.mapillary.com)), `*.pmx_*.cbin` ([Panoramax](https://panoramax.fr)) and `*.kv_*.cbin` ([KartaView](https://kartaview.org)). They are shared under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/), like the photos. They hold 3D corners, fingerprints and camera poses, not photos.

If you add tiles from any of them, add a row here.

| Tiles | Photos by | Taken | Source |
|---|---|---|---|
| `*.mly_r42.cbin` | adam2 | 16 June 2017 | [Mapillary sequence `ii7fvkju0hy4s25durag8h`](https://www.mapillary.com/app/?pKey=1805019476326157) |
| `*.mly_brrgiutfou.cbin` | laye | 17 May 2024 | [Mapillary `bRrGiUTFou1QHg7YWNdk5M`](https://www.mapillary.com/app/?pKey=414373681501348) |
| `*.mly_ad95rsmzaj.cbin` | southglos | 09 February 2026 | [Mapillary `Ad95rsMZaj1LhHwIW36xVY`](https://www.mapillary.com/app/?pKey=907851001780733) |
| `*.mly_353btmyy7z.cbin` | adam2 | 08 September 2020 | [Mapillary `353btmyy7zayivpriffben`](https://www.mapillary.com/app/?pKey=1633660893511415) |
| `*.mly_jjb0nrza50.cbin` | adam2 | 08 September 2020 | [Mapillary `jjb0nrza5039kldzwts9rc`](https://www.mapillary.com/app/?pKey=2995568107342815) |
| `*.mly_9p6z6cjkxw.cbin` | adam2 | 08 September 2020 | [Mapillary `9p6z6cjkxwg4xi8f2ci76a`](https://www.mapillary.com/app/?pKey=319507173137400) |
| `*.mly_f3ofvf63ra.cbin` | adam2 | 08 September 2020 | [Mapillary `f3ofvf63ra0gdxzlle0kmo`](https://www.mapillary.com/app/?pKey=470525210842162) |
| `*.mly_ukmvwllc3m.cbin` | edloach | 07 March 2015 | [Mapillary `uKmvWllc3m_JUErp4L7gfA`](https://www.mapillary.com/app/?pKey=201700845100050) |
| `*.mly_44cbee2nf1.cbin` | adam2 | 08 September 2020 | [Mapillary `44cbee2nf1q2don0gis1h3`](https://www.mapillary.com/app/?pKey=1044850112711436) |
| `*.mly_ugcjam84uj.cbin` | adam2 | 09 July 2020 | [Mapillary `ugcjam84ujva9tl6qe97ft`](https://www.mapillary.com/app/?pKey=3928329527273945) |
| `*.mly_9j196vjs1i.cbin` | adam2 | 09 July 2020 | [Mapillary `9j196vjs1i6xrer2mx6dpw`](https://www.mapillary.com/app/?pKey=470219454047679) |
| `*.mly_hfsawpijsz.cbin` | laye | 17 May 2024 | [Mapillary `hfSaWPIjszKrB01CiHDkx5`](https://www.mapillary.com/app/?pKey=1135125827818599) |
| `*.mly_slmvcfi1fx.cbin` | laye | 17 May 2024 | [Mapillary `SLmVcFI1fX93BweEQzNi8O`](https://www.mapillary.com/app/?pKey=969845447745691) |
| `*.mly_qhv5sxezlg.cbin` | laye | 17 May 2024 | [Mapillary `qHV5SXezlGpNy7rL9C6gRw`](https://www.mapillary.com/app/?pKey=814475463958231) |
| `*.mly_ilvegs_rds.cbin` | laye | 27 January 2019 | [Mapillary `ilVEgS_rdsgaVs_bpwmu6g`](https://www.mapillary.com/app/?pKey=892312494828776) |
| `*.mly_1hrtmpdsje.cbin` | adam2 | 13 July 2017 | [Mapillary `1hrtmpdsjer7opujdamgv8`](https://www.mapillary.com/app/?pKey=219967286219314) |
| `*.mly_9yuooiwe-y.cbin` | adam2 | 11 September 2017 | [Mapillary `9yUOOIwE-ydYdnkaVpbtQA`](https://www.mapillary.com/app/?pKey=1458594404485636) |
| `*.mly_l5pom9lq64.cbin` | adam2 | 08 September 2020 | [Mapillary `l5pom9lq64cj3qdh9f50aj`](https://www.mapillary.com/app/?pKey=1184029758735726) |
| `*.mly_y7kw53q29p.cbin` | adam2 | 09 July 2020 | [Mapillary `y7kw53q29pr12kvreo3ah7`](https://www.mapillary.com/app/?pKey=114128480744139) |
| `*.mly_qdv4ux4nfj.cbin` | adam2 | 09 July 2020 | [Mapillary `qdv4ux4nfjs8d15kbe3nmz`](https://www.mapillary.com/app/?pKey=4131363613582477) |
| `*.pmx_15ef291390.cbin` | Peter Bremer (Panoramax) | 02 July 2024 | [Panoramax `15ef2913-9051-`](https://api.panoramax.xyz/#focus=pic&pic=33d8728d-8041-49a4-bca7-6cada477f74d) |
| `*.kv_3556669.cbin` | leoaye (Kartaview) | 30 December 2018 | [Kartaview `3556669`](https://kartaview.org/details/3556669/0) |
| `*.mly_m4sq4tte98.cbin` | adam2 | 11 September 2017 | [Mapillary `M4sQ4tTe98tfcJ5DvSitSQ`](https://www.mapillary.com/app/?pKey=281473807036674) |
| `*.mly_xul5csythz.cbin` | Maganga | 29 March 2024 | [Mapillary `xUl5CSythzcfmYHIMEDB4e`](https://www.mapillary.com/app/?pKey=430287009389137) |
| `*.mly_rsufcndinx.cbin` | laye | 14 March 2019 | [Mapillary `RsUFcNdINX2OOsKBCQr3hw`](https://www.mapillary.com/app/?pKey=559757298340183) |
| `*.mly_nmjddq1uf6.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=815125082450173) |
| `*.mly_rgr4fwiou3.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `Rgr4fWIou30Etq`](https://www.mapillary.com/app/?pKey=856790122491027) |
| `*.mly_cjynurdbhl.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `cjYnURDBHLiCw0`](https://www.mapillary.com/app/?pKey=862262052618999) |
| `*.mly_babto47mg4.cbin` | adam2 (Mapillary) | 08 September 2020 | [Mapillary `babto47mg4bd7w`](https://www.mapillary.com/app/?pKey=473129283976904) |
| `*.mly_325lzg6b5w.cbin` | lvl5 (Mapillary) | 24 September 2017 | [Mapillary `325lzg6b5wfm3e`](https://www.mapillary.com/app/?pKey=1746353148867981) |
| `*.mly_ntejo0fd4h.cbin` | 4004 (Mapillary) | 10 June 2026 | [Mapillary `nTeJO0Fd4HizYZ`](https://www.mapillary.com/app/?pKey=4024089924553404) |
| `*.mly_srbyd12zsr.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `srbyd12zSRIWYg`](https://www.mapillary.com/app/?pKey=186480486627668) |
| `*.mly_blihfzsn2v.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `BLIhFZsn2veAxb`](https://www.mapillary.com/app/?pKey=1394397859287045) |
| `*.mly_uapwaehw4f.cbin` | adam2 (Mapillary) | 08 September 2020 | [Mapillary `uapwaehw4fr5v2`](https://www.mapillary.com/app/?pKey=384078726145770) |
| `*.mly_nnvvicf6l7.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `NnVvICF6L7WObZ`](https://www.mapillary.com/app/?pKey=1069510922197235) |
| `*.mly_6aftetebzi.cbin` | RyanBush (Mapillary) | 23 October 2025 | [Mapillary `6AfTetEBziUJIM`](https://www.mapillary.com/app/?pKey=1528121905096210) |
| `*.mly_6mgcapzi90.cbin` | adam2 (Mapillary) | 08 September 2020 | [Mapillary `6mgcapzi90vdfs`](https://www.mapillary.com/app/?pKey=3951237408285840) |
| `*.mly_v9mozm114s.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `v9mozm114slxq1`](https://www.mapillary.com/app/?pKey=1636987436690517) |
| `*.mly_9i2s2eh2vl.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `9i2s2eh2vltz9u`](https://www.mapillary.com/app/?pKey=761855174485353) |
| `*.mly_8lw4r6h8i6.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `8lw4r6h8i6geng`](https://www.mapillary.com/app/?pKey=1138516390001880) |
| `*.mly_g5h6b5pst8.cbin` | kjblwk (Mapillary) | 25 June 2018 | [Mapillary `g5H6b5pST8iP_b`](https://www.mapillary.com/app/?pKey=138720791561615) |
| `*.pmx_553597f524.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `553597f5-2458-`](https://api.panoramax.xyz/#focus=pic&pic=85f973f3-97f4-4e92-932b-455c083f5bd3) |
| `*.pmx_bc07121df1.cbin` | Peter Bremer (Panoramax) | 05 July 2024 | [Panoramax `bc07121d-f15c-`](https://api.panoramax.xyz/#focus=pic&pic=b3df91da-5ac5-4728-b856-ffe13c1efcad) |
| `*.pmx_1da8b52429.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `1da8b524-2953-`](https://api.panoramax.xyz/#focus=pic&pic=f9fe5c0d-a2a7-4e11-abe0-3d9e1c56e550) |
| `*.pmx_9ab51072c0.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `9ab51072-c018-`](https://api.panoramax.xyz/#focus=pic&pic=c988052d-007d-4922-b909-03e35cd117de) |
| `*.pmx_6e43cc4607.cbin` | Robot8A (Panoramax) | 17 November 2024 | [Panoramax `6e43cc46-0717-`](https://api.panoramax.xyz/#focus=pic&pic=77e4e092-934d-4b9b-8dec-c14b0cc30513) |
| `*.mly_f5o5ugxs8m.cbin` | yannick01 (Mapillary) | 22 September 2020 | [Mapillary `f5o5ugxs8mc9h7`](https://www.mapillary.com/app/?pKey=1644281855766567) |
| `*.mly_jnzohwv022.cbin` | adam2 (Mapillary) | 08 September 2020 | [Mapillary `jnzohwv0227jew`](https://www.mapillary.com/app/?pKey=257906256025528) |
| `*.mly_77e1w1t0ga.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `77e1w1t0ga7025`](https://www.mapillary.com/app/?pKey=480421786407069) |
| `*.mly_ehlp61yy8v.cbin` | adam2 (Mapillary) | 30 August 2018 | [Mapillary `ehlp61yy8vwxpw`](https://www.mapillary.com/app/?pKey=114508570686920) |
| `*.mly_gnj7dc9yr5.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=455930628805912) |
| `*.mly_uvdpme3znx.cbin` | 4004 (Mapillary) | 09 June 2026 | [Mapillary `uvdpMe3zNX59rb`](https://www.mapillary.com/app/?pKey=929230299526918) |
| `*.mly_1y7nhcfeqk.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `1Y7nHcFEqkaqon`](https://www.mapillary.com/app/?pKey=2847651102114016) |
| `*.mly_ntv3eaj3ug.cbin` | adam2 (Mapillary) | 21 August 2019 | [Mapillary `ntv3eaj3ugl35c`](https://www.mapillary.com/app/?pKey=1876307445866263) |
| `*.mly_rqelsujwqb.cbin` | editid (Mapillary) | 25 April 2025 | [Mapillary `RQElSUJWqBZNFz`](https://www.mapillary.com/app/?pKey=2373575686354145) |
| `*.mly_xupe2znj3i.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `xupe2znJ3iCKN1`](https://www.mapillary.com/app/?pKey=1060198796591719) |
| `*.mly_78zpkrtqg2.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `78zpkRTqG2hcHj`](https://www.mapillary.com/app/?pKey=1112011814488481) |
| `*.mly_ufgqqlekm6.cbin` | swinetown (Mapillary) | 26 June 2026 | [Mapillary `UFGQqleKM60dbh`](https://www.mapillary.com/app/?pKey=3084165321780459) |
| `*.mly_osjk4soft2.cbin` | swinetown (Mapillary) | 26 June 2026 | [Mapillary `OsJK4SoFt2mTqU`](https://www.mapillary.com/app/?pKey=1704177987143274) |
| `*.kv_1338255.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.mly_kmm0wgfwty.cbin` | james (Mapillary) | 24 April 2014 | [Mapillary `kMm0WGfWTYLIqT`](https://www.mapillary.com/app/?pKey=2409544739189012) |
| `*.mly_fqpon1jyqz.cbin` | rsandu (Mapillary) | 31 March 2018 | [Mapillary `FQPON1jYqzAW1B`](https://www.mapillary.com/app/?pKey=284530233146985) |
| `*.mly_i9loqdxepo.cbin` | mapeadora (Mapillary) | 03 May 2022 | [Mapillary `I9lOqdxEpoJKYP`](https://www.mapillary.com/app/?pKey=1156480861876017) |
| `*.pmx_40108aa21c.cbin` | Robot8A (Panoramax) | 16 November 2024 | [Panoramax `40108aa2-1ce5-`](https://api.panoramax.xyz/#focus=pic&pic=7c1be900-2825-4dc1-b243-54d522515517) |
| `*.mly_mj83owb4ve.cbin` | RyanBush (Mapillary) | 05 April 2026 | [Mapillary `Mj83oWB4VEe9LS`](https://www.mapillary.com/app/?pKey=1630263518027507) |
| `*.mly_sdip2luu1s.cbin` | RyanBush (Mapillary) | 05 April 2026 | [Mapillary `SDip2luU1swC6v`](https://www.mapillary.com/app/?pKey=987763957049323) |
| `*.pmx_4ec7b5799d.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `4ec7b579-9dc1-`](https://api.panoramax.xyz/#focus=pic&pic=b84052ca-bba9-4ba7-8474-42eab2794927) |
| `*.pmx_5d2a769f5f.cbin` | Peter Bremer (Panoramax) | 05 July 2024 | [Panoramax `5d2a769f-5f6b-`](https://api.panoramax.xyz/#focus=pic&pic=3efad2fa-48b6-4658-9e1b-b98afb6f828c) |
| `*.mly_yvs3t9hy7r.cbin` | jris (Mapillary) | 09 September 2019 | [Mapillary `yvs3t9hy7rkxau`](https://www.mapillary.com/app/?pKey=522485688774458) |
| `*.mly_s2yc46v60k.cbin` | jris (Mapillary) | 09 September 2019 | [Mapillary `s2yc46v60klqef`](https://www.mapillary.com/app/?pKey=1409265762779918) |
| `*.mly_ptnwozdl6c.cbin` | RyanBush (Mapillary) | 05 April 2026 | [Mapillary `PTnwOzDL6ciklg`](https://www.mapillary.com/app/?pKey=940578738939443) |
| `*.mly_4fw6obx160.cbin` | wasd42 (Mapillary) | 20 June 2020 | [Mapillary `4fw6obx1609f8b`](https://www.mapillary.com/app/?pKey=854341965173322) |
| `*.mly_io3skmvbfw.cbin` | RyanBush (Mapillary) | 03 April 2026 | [Mapillary `iO3skmvBFw2gLf`](https://www.mapillary.com/app/?pKey=1614423013099346) |
| `*.pmx_c364bda212.cbin` | Peter Bremer (Panoramax) | 02 July 2024 | [Panoramax `c364bda2-129b-`](https://api.panoramax.xyz/#focus=pic&pic=28e835e4-c599-404b-8eec-6efde1f72376) |
| `*.mly_mufifihi99.cbin` | jris (Mapillary) | 07 September 2019 | [Mapillary `mufifihi99svje`](https://www.mapillary.com/app/?pKey=295606012230132) |
| `*.mly_wgpbvj6od1.cbin` | erias (Mapillary) | 28 July 2022 | [Mapillary `wgpBVj6oD1KAm9`](https://www.mapillary.com/app/?pKey=1039493340035745) |
| `*.mly_qbh2egj6vl.cbin` | erias (Mapillary) | 28 July 2022 | [Mapillary `qBH2eGj6vLEkrM`](https://www.mapillary.com/app/?pKey=1031965187761012) |
| `*.mly_s76ievzu1z.cbin` | erias (Mapillary) | 28 July 2022 | [Mapillary `S76iEVZu1zF5rf`](https://www.mapillary.com/app/?pKey=1280386389209578) |
| `*.mly_v5yr2dtrpa.cbin` | wasd42 (Mapillary) | 12 November 2025 | [Mapillary `V5Yr2DTRPAG68e`](https://www.mapillary.com/app/?pKey=858468296743265) |
| `*.mly_yqtgdzj8t0.cbin` | RyanBush (Mapillary) | 03 April 2026 | [Mapillary `YqtGdZJ8T03ShI`](https://www.mapillary.com/app/?pKey=1653665708999502) |
| `*.mly_ho8odlv7_s0.cbin` | laye (Mapillary) | 17 August 2018 | [Mapillary `HO8oDLv78tHl-o`](https://www.mapillary.com/app/?pKey=1654787644909889) |
| `*.mly_afqqru3p_s0.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=1608543862678980) |
| `*.mly_afqqru3p_s3.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=373947604011721) |
| `*.mly_f3oa2wp5_s0.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=310177607241890) |
| `*.mly_afqqru3p_s1.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=908885553014481) |
| `*.mly_f3oa2wp5_s2.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=775779483306082) |
| `*.mly_rqelsujw_s0.cbin` | editid (Mapillary) | 25 April 2025 | [Mapillary `RQElSUJWqBZNFz`](https://www.mapillary.com/app/?pKey=1316705802738685) |
| `*.mly_9ottcqmc_s0.cbin` | adam2 (Mapillary) | 27 June 2017 | [Mapillary `9ottcqmczuonii`](https://www.mapillary.com/app/?pKey=168801158469017) |
| `*.mly_7gjv32cs_s0.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `7gjv32cs3tv9pn`](https://www.mapillary.com/app/?pKey=491279132075780) |
| `*.mly_rfc4g8ux_s0.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `rfc4g8uxityjms`](https://www.mapillary.com/app/?pKey=278945880590429) |
| `*.mly_gnj7dc9y_s1.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=284875649819738) |
| `*.mly_f3oa2wp5_s3.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=3039974269618857) |
| `*.mly_xehqo7ak_s0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `XeHQo7akMGEqAd`](https://www.mapillary.com/app/?pKey=1008805760694070) |
| `*.mly_vytg9wet_s0.cbin` | chrisw100 (Mapillary) | 28 May 2019 | [Mapillary `vytg9wetq3bb6u`](https://www.mapillary.com/app/?pKey=996932057717828) |
| `*.mly_3bxnyaku_s0.cbin` | edloach (Mapillary) | 23 October 2023 | [Mapillary `3BxNyaKU5XiP9F`](https://www.mapillary.com/app/?pKey=706975644228622) |
| `*.mly_adhfz9wg_s0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `ADhFZ9WGiCJSbj`](https://www.mapillary.com/app/?pKey=395863996403471) |
| `*.mly_zg9ipio7_s0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `zg9ipIo72wWr64`](https://www.mapillary.com/app/?pKey=985771066625703) |
| `*.mly_mvxkj8zw_s0.cbin` | mr1 (Mapillary) | 31 August 2026 | [Mapillary `mVxkj8ZW1dYFtO`](https://www.mapillary.com/app/?pKey=1089226920226287) |
| `*.mly_t5n3rnqp_s0.cbin` | adam2 (Mapillary) | 22 August 2019 | [Mapillary `t5n3rnqpjrzdd3`](https://www.mapillary.com/app/?pKey=212932840420598) |
| `*.mly_ewqaq4sn_s0.cbin` | laye (Mapillary) | 27 January 2019 | [Mapillary `ewqaQ4snHAsHl4`](https://www.mapillary.com/app/?pKey=3576648422440537) |
| `*.mly_ukmvwllc_s0.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `uKmvWllc3m_JUE`](https://www.mapillary.com/app/?pKey=3956690961065192) |
| `*.mly_ortu09wx_s1.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `OrtU09WxTtmjbO`](https://www.mapillary.com/app/?pKey=1146290699170702) |
| `*.mly_gbvhvuuc_s0.cbin` | adam2 (Mapillary) | 16 February 2017 | [Mapillary `gBVHVUUcBgRdx9`](https://www.mapillary.com/app/?pKey=787236512187504) |
| `*.mly_f3oa2wp5_s1.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=957393535090484) |
| `*.mly_m36tjxon_s0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `m36tjxONRhLvno`](https://www.mapillary.com/app/?pKey=1709567309780882) |
| `*.mly_4cf1ieip_s0.cbin` | adam2 (Mapillary) | 21 August 2019 | [Mapillary `4cf1ieipdhvcki`](https://www.mapillary.com/app/?pKey=759141144723927) |
| `*.mly_qdv4ux4n_s0.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `qdv4ux4nfjs8d1`](https://www.mapillary.com/app/?pKey=497659804716682) |
| `*.mly_ortu09wx_s0.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `OrtU09WxTtmjbO`](https://www.mapillary.com/app/?pKey=203954777996536) |
| `*.mly_rix5hw5t_s0.cbin` | adam2 (Mapillary) | 21 August 2019 | [Mapillary `rix5hw5thpkg9x`](https://www.mapillary.com/app/?pKey=489460722304257) |
| `*.mly_f3oa2wp5_s4.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=530614117962475) |
| `*.mly_rux2354b_s0.cbin` | adam2 (Mapillary) | 04 September 2019 | [Mapillary `rux2354blyjz89`](https://www.mapillary.com/app/?pKey=1360727784311322) |
| `*.mly_ukmvwllc_s1.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `uKmvWllc3m_JUE`](https://www.mapillary.com/app/?pKey=294493335569422) |
| `*.mly_httdwjov_s0.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `HttDWJovwlQcWM`](https://www.mapillary.com/app/?pKey=153174696781578) |
| `*.mly_afqqru3p_s2.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=754193698792717) |
| `*.mly_69k4l2x3_s0.cbin` | chrisw100 (Mapillary) | 28 May 2019 | [Mapillary `69k4l2x34l9ku3`](https://www.mapillary.com/app/?pKey=824845058385113) |
| `*.mly_zotq2iox_s0.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `ZoTQ2IOXemE6Lk`](https://www.mapillary.com/app/?pKey=4083573978639723) |
| `*.mly_ad95rsmz_s0.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `Ad95rsMZaj1LhH`](https://www.mapillary.com/app/?pKey=1394770788584754) |
| `*.mly_qzp3zrej_s0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `qZp3zrej6tvYHN`](https://www.mapillary.com/app/?pKey=851001693203619) |
| `*.mly_9i2s2eh2_s0.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `9i2s2eh2vltz9u`](https://www.mapillary.com/app/?pKey=314296123561730) |
| `*.mly_pjfnlt1c_s1.cbin` | adam2 (Mapillary) | 15 November 2018 | [Mapillary `pjfnlt1c2plgk0`](https://www.mapillary.com/app/?pKey=318699379687245) |
| `*.mly_rv1x4z6w_s0.cbin` | adam2 (Mapillary) | 24 January 2018 | [Mapillary `rv1x4z6wz00b54`](https://www.mapillary.com/app/?pKey=1477928985932227) |
| `*.mly_69k4l2x3_s1.cbin` | chrisw100 (Mapillary) | 28 May 2019 | [Mapillary `69k4l2x34l9ku3`](https://www.mapillary.com/app/?pKey=129231915835243) |
| `*.mly_gbvhvuuc_s1.cbin` | adam2 (Mapillary) | 16 February 2017 | [Mapillary `gBVHVUUcBgRdx9`](https://www.mapillary.com/app/?pKey=1991443581014533) |
| `*.mly_lsa9hp73_s0.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `lsa9hp73quyhun`](https://www.mapillary.com/app/?pKey=311422473724273) |
| `*.mly_qdv4ux4n_s1.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `qdv4ux4nfjs8d1`](https://www.mapillary.com/app/?pKey=461861598222097) |
| `*.mly_39ao4hrq_s0.cbin` | tallguy (Mapillary) | 31 May 2025 | [Mapillary `39AO4HRQFflubc`](https://www.mapillary.com/app/?pKey=1049202616695837) |
| `*.mly_gnj7dc9y_s2.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=737551520224378) |
| `*.mly_ipfaq1uc_s1.cbin` | tallguy (Mapillary) | 31 May 2025 | [Mapillary `iPfAQ1UcbwHFDV`](https://www.mapillary.com/app/?pKey=1068128888558567) |
| `*.mly_gnj7dc9y_s0.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=455930628805912) |
| `*.mly_ii7fvkju_s0.cbin` | adam2 (Mapillary) | 16 June 2017 | [Mapillary `ii7fvkju0hy4s2`](https://www.mapillary.com/app/?pKey=1810079082485618) |
| `*.mly_nmjddq1u_s4.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=206969060977420) |
| `*.mly_yms50dup_s0.cbin` | 4004 (Mapillary) | 10 June 2026 | [Mapillary `yMS50duP9ctb3C`](https://www.mapillary.com/app/?pKey=2216460052530794) |
| `*.mly_ipfaq1uc_s0.cbin` | tallguy (Mapillary) | 31 May 2025 | [Mapillary `iPfAQ1UcbwHFDV`](https://www.mapillary.com/app/?pKey=746619231047902) |
| `*.mly_xb4rjaow_s1.cbin` | adam2 (Mapillary) | 04 September 2019 | [Mapillary `xb4rjaow7obsvq`](https://www.mapillary.com/app/?pKey=1373205793052116) |
| `*.kv_1338255_p.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_3556669_p.cbin` | leoaye (Kartaview) | 30 December 2018 | [Kartaview `3556669`](https://kartaview.org/details/3556669/0) |
| `*.mly_1hrtmpdsje_p.cbin` | adam2 | 13 July 2017 | [Mapillary `1hrtmpdsjer7opujdamgv8`](https://www.mapillary.com/app/?pKey=219967286219314) |
| `*.mly_1y7nhcfe_s2_p.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `1Y7nHcFEqkaqon`](https://www.mapillary.com/app/?pKey=4011085182302874) |
| `*.mly_353btmyy7z_p.cbin` | adam2 | 08 September 2020 | [Mapillary `353btmyy7zayivpriffben`](https://www.mapillary.com/app/?pKey=1633660893511415) |
| `*.mly_3bxnyaku_s0_p.cbin` | edloach (Mapillary) | 23 October 2023 | [Mapillary `3BxNyaKU5XiP9F`](https://www.mapillary.com/app/?pKey=706975644228622) |
| `*.mly_4cf1ieip_s0_p.cbin` | adam2 (Mapillary) | 21 August 2019 | [Mapillary `4cf1ieipdhvcki`](https://www.mapillary.com/app/?pKey=759141144723927) |
| `*.mly_4fw6obx160_p.cbin` | wasd42 (Mapillary) | 20 June 2020 | [Mapillary `4fw6obx1609f8b`](https://www.mapillary.com/app/?pKey=854341965173322) |
| `*.mly_69k4l2x3_s0_p.cbin` | chrisw100 (Mapillary) | 28 May 2019 | [Mapillary `69k4l2x34l9ku3`](https://www.mapillary.com/app/?pKey=824845058385113) |
| `*.mly_69k4l2x3_s1_p.cbin` | chrisw100 (Mapillary) | 28 May 2019 | [Mapillary `69k4l2x34l9ku3`](https://www.mapillary.com/app/?pKey=129231915835243) |
| `*.mly_7gjv32cs_s0_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `7gjv32cs3tv9pn`](https://www.mapillary.com/app/?pKey=491279132075780) |
| `*.mly_8fkrsjqj_s0_p.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `8FKrSjqJ3My7i5`](https://www.mapillary.com/app/?pKey=484280357362688) |
| `*.mly_8fkrsjqj_s1_p.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `8FKrSjqJ3My7i5`](https://www.mapillary.com/app/?pKey=3950471221946582) |
| `*.mly_9ottcqmc_s0_p.cbin` | adam2 (Mapillary) | 27 June 2017 | [Mapillary `9ottcqmczuonii`](https://www.mapillary.com/app/?pKey=168801158469017) |
| `*.mly_adhfz9wg_s0_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `ADhFZ9WGiCJSbj`](https://www.mapillary.com/app/?pKey=395863996403471) |
| `*.mly_ehlp61yy8v_p.cbin` | adam2 (Mapillary) | 30 August 2018 | [Mapillary `ehlp61yy8vwxpw`](https://www.mapillary.com/app/?pKey=114508570686920) |
| `*.mly_ehlp61yy_s0_p.cbin` | adam2 (Mapillary) | 30 August 2018 | [Mapillary `ehlp61yy8vwxpw`](https://www.mapillary.com/app/?pKey=2194112050725527) |
| `*.mly_ewqaq4sn_s0_p.cbin` | laye (Mapillary) | 27 January 2019 | [Mapillary `ewqaQ4snHAsHl4`](https://www.mapillary.com/app/?pKey=3576648422440537) |
| `*.mly_ewqaq4sn_s1_p.cbin` | laye (Mapillary) | 27 January 2019 | [Mapillary `ewqaQ4snHAsHl4`](https://www.mapillary.com/app/?pKey=137104378436753) |
| `*.mly_fcmf3ozr_s0_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `FCMf3ozrGkcQDh`](https://www.mapillary.com/app/?pKey=842251264201116) |
| `*.mly_gnj7dc9y_s2_p.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=737551520224378) |
| `*.mly_gnj7dc9yr5_p.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=455930628805912) |
| `*.mly_hfsawpijsz_p.cbin` | laye | 17 May 2024 | [Mapillary `hfSaWPIjszKrB01CiHDkx5`](https://www.mapillary.com/app/?pKey=1135125827818599) |
| `*.mly_hyrckyvt_s0_p.cbin` | techie2000 (Mapillary) | 11 May 2020 | [Mapillary `hyrckyvtfbw9wz`](https://www.mapillary.com/app/?pKey=1076292696228057) |
| `*.mly_ii7fvkju_s0_p.cbin` | adam2 (Mapillary) | 16 June 2017 | [Mapillary `ii7fvkju0hy4s2`](https://www.mapillary.com/app/?pKey=1810079082485618) |
| `*.mly_ilvegs_rds_p.cbin` | laye | 27 January 2019 | [Mapillary `ilVEgS_rdsgaVs_bpwmu6g`](https://www.mapillary.com/app/?pKey=892312494828776) |
| `*.mly_ipfaq1uc_s0_p.cbin` | tallguy (Mapillary) | 31 May 2025 | [Mapillary `iPfAQ1UcbwHFDV`](https://www.mapillary.com/app/?pKey=746619231047902) |
| `*.mly_jnzohwv022_p.cbin` | adam2 (Mapillary) | 08 September 2020 | [Mapillary `jnzohwv0227jew`](https://www.mapillary.com/app/?pKey=257906256025528) |
| `*.mly_kmm0wgfwty_p.cbin` | james (Mapillary) | 24 April 2014 | [Mapillary `kMm0WGfWTYLIqT`](https://www.mapillary.com/app/?pKey=2409544739189012) |
| `*.mly_l5ghr0vr_s0_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `l5ghr0vr36zvm7`](https://www.mapillary.com/app/?pKey=1423160564699396) |
| `*.mly_l5ghr0vr_s4_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `l5ghr0vr36zvm7`](https://www.mapillary.com/app/?pKey=3936708566406243) |
| `*.mly_m36tjxon_s0_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `m36tjxONRhLvno`](https://www.mapillary.com/app/?pKey=1709567309780882) |
| `*.mly_mvxkj8zw_s0_p.cbin` | mr1 (Mapillary) | 31 August 2026 | [Mapillary `mVxkj8ZW1dYFtO`](https://www.mapillary.com/app/?pKey=1089226920226287) |
| `*.mly_nmjddq1u_s2_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=176540937666824) |
| `*.mly_nmjddq1u_s5_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=206969060977420) |
| `*.mly_nnvvicf6l7_p.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `NnVvICF6L7WObZ`](https://www.mapillary.com/app/?pKey=1069510922197235) |
| `*.mly_ntv3eaj3ug_p.cbin` | adam2 (Mapillary) | 21 August 2019 | [Mapillary `ntv3eaj3ugl35c`](https://www.mapillary.com/app/?pKey=1876307445866263) |
| `*.mly_ortu09wx_s1_p.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `OrtU09WxTtmjbO`](https://www.mapillary.com/app/?pKey=1146290699170702) |
| `*.mly_osjk4soft2_p.cbin` | swinetown (Mapillary) | 26 June 2026 | [Mapillary `OsJK4SoFt2mTqU`](https://www.mapillary.com/app/?pKey=1704177987143274) |
| `*.mly_pgzktb79_s0_p.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `Pgzktb79eEbLOP`](https://www.mapillary.com/app/?pKey=280654127103723) |
| `*.mly_ptnwozdl6c_p.cbin` | RyanBush (Mapillary) | 05 April 2026 | [Mapillary `PTnwOzDL6ciklg`](https://www.mapillary.com/app/?pKey=940578738939443) |
| `*.mly_qbh2egj6vl_p.cbin` | erias (Mapillary) | 28 July 2022 | [Mapillary `qBH2eGj6vLEkrM`](https://www.mapillary.com/app/?pKey=1031965187761012) |
| `*.mly_qdv4ux4n_s0_p.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `qdv4ux4nfjs8d1`](https://www.mapillary.com/app/?pKey=497659804716682) |
| `*.mly_qhv5sxez_s0_p.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `qHV5SXezlGpNy7`](https://www.mapillary.com/app/?pKey=814475463958231) |
| `*.mly_qhv5sxezlg_p.cbin` | laye | 17 May 2024 | [Mapillary `qHV5SXezlGpNy7rL9C6gRw`](https://www.mapillary.com/app/?pKey=814475463958231) |
| `*.mly_qzp3zrej_s0_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `qZp3zrej6tvYHN`](https://www.mapillary.com/app/?pKey=851001693203619) |
| `*.mly_rfc4g8ux_s0_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `rfc4g8uxityjms`](https://www.mapillary.com/app/?pKey=278945880590429) |
| `*.mly_rfc4g8ux_s1_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `rfc4g8uxityjms`](https://www.mapillary.com/app/?pKey=891857388339162) |
| `*.mly_rgr4fwiou3_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `Rgr4fWIou30Etq`](https://www.mapillary.com/app/?pKey=856790122491027) |
| `*.mly_rix5hw5t_s0_p.cbin` | adam2 (Mapillary) | 21 August 2019 | [Mapillary `rix5hw5thpkg9x`](https://www.mapillary.com/app/?pKey=489460722304257) |
| `*.mly_rsufcndinx_p.cbin` | laye | 14 March 2019 | [Mapillary `RsUFcNdINX2OOsKBCQr3hw`](https://www.mapillary.com/app/?pKey=559757298340183) |
| `*.mly_rv1x4z6w_s0_p.cbin` | adam2 (Mapillary) | 24 January 2018 | [Mapillary `rv1x4z6wz00b54`](https://www.mapillary.com/app/?pKey=1477928985932227) |
| `*.mly_s2yc46v60k_p.cbin` | jris (Mapillary) | 09 September 2019 | [Mapillary `s2yc46v60klqef`](https://www.mapillary.com/app/?pKey=1409265762779918) |
| `*.mly_srbyd12zsr_p.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `srbyd12zSRIWYg`](https://www.mapillary.com/app/?pKey=186480486627668) |
| `*.mly_t5n3rnqp_s0_p.cbin` | adam2 (Mapillary) | 22 August 2019 | [Mapillary `t5n3rnqpjrzdd3`](https://www.mapillary.com/app/?pKey=212932840420598) |
| `*.mly_ufgqqlekm6_p.cbin` | swinetown (Mapillary) | 26 June 2026 | [Mapillary `UFGQqleKM60dbh`](https://www.mapillary.com/app/?pKey=3084165321780459) |
| `*.mly_ukmvwllc3m_p.cbin` | edloach | 07 March 2015 | [Mapillary `uKmvWllc3m_JUErp4L7gfA`](https://www.mapillary.com/app/?pKey=201700845100050) |
| `*.mly_ukmvwllc_s1_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `uKmvWllc3m_JUE`](https://www.mapillary.com/app/?pKey=294493335569422) |
| `*.mly_uszlc7by_s1_p.cbin` | laye (Mapillary) | 17 October 2019 | [Mapillary `USZLC7byiZNVGy`](https://www.mapillary.com/app/?pKey=747139825965800) |
| `*.mly_uvdpme3z_s0_p.cbin` | 4004 (Mapillary) | 09 June 2026 | [Mapillary `uvdpMe3zNX59rb`](https://www.mapillary.com/app/?pKey=929230299526918) |
| `*.mly_uvdpme3znx_p.cbin` | 4004 (Mapillary) | 09 June 2026 | [Mapillary `uvdpMe3zNX59rb`](https://www.mapillary.com/app/?pKey=929230299526918) |
| `*.mly_v5yr2dtrpa_p.cbin` | wasd42 (Mapillary) | 12 November 2025 | [Mapillary `V5Yr2DTRPAG68e`](https://www.mapillary.com/app/?pKey=858468296743265) |
| `*.mly_vytg9wet_s0_p.cbin` | chrisw100 (Mapillary) | 28 May 2019 | [Mapillary `vytg9wetq3bb6u`](https://www.mapillary.com/app/?pKey=996932057717828) |
| `*.pmx_15ef291390_p.cbin` | Peter Bremer (Panoramax) | 02 July 2024 | [Panoramax `15ef2913-9051-`](https://api.panoramax.xyz/#focus=pic&pic=33d8728d-8041-49a4-bca7-6cada477f74d) |
| `*.pmx_4ec7b5799d_p.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `4ec7b579-9dc1-`](https://api.panoramax.xyz/#focus=pic&pic=b84052ca-bba9-4ba7-8474-42eab2794927) |
| `*.pmx_5d2a769f5f_p.cbin` | Peter Bremer (Panoramax) | 05 July 2024 | [Panoramax `5d2a769f-5f6b-`](https://api.panoramax.xyz/#focus=pic&pic=3efad2fa-48b6-4658-9e1b-b98afb6f828c) |
| `*.pmx_6e43cc4607_p.cbin` | Robot8A (Panoramax) | 17 November 2024 | [Panoramax `6e43cc46-0717-`](https://api.panoramax.xyz/#focus=pic&pic=77e4e092-934d-4b9b-8dec-c14b0cc30513) |
| `*.pmx_c364bda212_p.cbin` | Peter Bremer (Panoramax) | 02 July 2024 | [Panoramax `c364bda2-129b-`](https://api.panoramax.xyz/#focus=pic&pic=28e835e4-c599-404b-8eec-6efde1f72376) |
| `*.mly_1y7nhcfeqk_p.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `1Y7nHcFEqkaqon`](https://www.mapillary.com/app/?pKey=2847651102114016) |
| `*.mly_325lzg6b5w_p.cbin` | lvl5 (Mapillary) | 24 September 2017 | [Mapillary `325lzg6b5wfm3e`](https://www.mapillary.com/app/?pKey=1746353148867981) |
| `*.mly_39ao4hrq_s0_p.cbin` | tallguy (Mapillary) | 31 May 2025 | [Mapillary `39AO4HRQFflubc`](https://www.mapillary.com/app/?pKey=1049202616695837) |
| `*.mly_78zpkrtqg2_p.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `78zpkRTqG2hcHj`](https://www.mapillary.com/app/?pKey=1112011814488481) |
| `*.mly_8lw4r6h8i6_p.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `8lw4r6h8i6geng`](https://www.mapillary.com/app/?pKey=1138516390001880) |
| `*.mly_9ottcqmc_s1_p.cbin` | adam2 (Mapillary) | 27 June 2017 | [Mapillary `9ottcqmczuonii`](https://www.mapillary.com/app/?pKey=287984489569738) |
| `*.mly_9yuooiwe-y_p.cbin` | adam2 | 11 September 2017 | [Mapillary `9yUOOIwE-ydYdnkaVpbtQA`](https://www.mapillary.com/app/?pKey=1458594404485636) |
| `*.mly_ad95rsmz_s0_p.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `Ad95rsMZaj1LhH`](https://www.mapillary.com/app/?pKey=1394770788584754) |
| `*.mly_afqqru3p_s0_p.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=1608543862678980) |
| `*.mly_afqqru3p_s1_p.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=908885553014481) |
| `*.mly_afqqru3p_s2_p.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=754193698792717) |
| `*.mly_afqqru3p_s3_p.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `afqqru3pj4y4r5`](https://www.mapillary.com/app/?pKey=373947604011721) |
| `*.mly_babto47mg4_p.cbin` | adam2 (Mapillary) | 08 September 2020 | [Mapillary `babto47mg4bd7w`](https://www.mapillary.com/app/?pKey=473129283976904) |
| `*.mly_blihfzsn2v_p.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `BLIhFZsn2veAxb`](https://www.mapillary.com/app/?pKey=1394397859287045) |
| `*.mly_brrgiutfou_p.cbin` | laye | 17 May 2024 | [Mapillary `bRrGiUTFou1QHg7YWNdk5M`](https://www.mapillary.com/app/?pKey=414373681501348) |
| `*.mly_cjynurdbhl_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `cjYnURDBHLiCw0`](https://www.mapillary.com/app/?pKey=862262052618999) |
| `*.mly_f3oa2wp5_s0_p.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=310177607241890) |
| `*.mly_f3oa2wp5_s1_p.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=957393535090484) |
| `*.mly_f3oa2wp5_s2_p.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=775779483306082) |
| `*.mly_f3oa2wp5_s3_p.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=3039974269618857) |
| `*.mly_f3oa2wp5_s4_p.cbin` | adam2 (Mapillary) | 28 April 2017 | [Mapillary `F3OA2wp5jDNEZB`](https://www.mapillary.com/app/?pKey=530614117962475) |
| `*.mly_f5o5ugxs8m_p.cbin` | yannick01 (Mapillary) | 22 September 2020 | [Mapillary `f5o5ugxs8mc9h7`](https://www.mapillary.com/app/?pKey=1644281855766567) |
| `*.mly_g5h6b5pst8_p.cbin` | kjblwk (Mapillary) | 25 June 2018 | [Mapillary `g5H6b5pST8iP_b`](https://www.mapillary.com/app/?pKey=138720791561615) |
| `*.mly_gbvhvuuc_s0_p.cbin` | adam2 (Mapillary) | 16 February 2017 | [Mapillary `gBVHVUUcBgRdx9`](https://www.mapillary.com/app/?pKey=787236512187504) |
| `*.mly_gbvhvuuc_s1_p.cbin` | adam2 (Mapillary) | 16 February 2017 | [Mapillary `gBVHVUUcBgRdx9`](https://www.mapillary.com/app/?pKey=1991443581014533) |
| `*.mly_gkp3givk_s0_p.cbin` | techie2000 (Mapillary) | 11 May 2020 | [Mapillary `gkp3givk9danzr`](https://www.mapillary.com/app/?pKey=297734951842564) |
| `*.mly_gnj7dc9y_s0_p.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=455930628805912) |
| `*.mly_gnj7dc9y_s1_p.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `GNj7dc9yR5eDk9`](https://www.mapillary.com/app/?pKey=284875649819738) |
| `*.mly_ho8odlv7_s0_p.cbin` | laye (Mapillary) | 17 August 2018 | [Mapillary `HO8oDLv78tHl-o`](https://www.mapillary.com/app/?pKey=1654787644909889) |
| `*.mly_httdwjov_s0_p.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `HttDWJovwlQcWM`](https://www.mapillary.com/app/?pKey=153174696781578) |
| `*.mly_io3skmvbfw_p.cbin` | RyanBush (Mapillary) | 03 April 2026 | [Mapillary `iO3skmvBFw2gLf`](https://www.mapillary.com/app/?pKey=1614423013099346) |
| `*.mly_ipfaq1uc_s1_p.cbin` | tallguy (Mapillary) | 31 May 2025 | [Mapillary `iPfAQ1UcbwHFDV`](https://www.mapillary.com/app/?pKey=1068128888558567) |
| `*.mly_k397y4s1_s1_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `k397y4s10xx89h`](https://www.mapillary.com/app/?pKey=870690237138662) |
| `*.mly_l5ghr0vr_s1_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `l5ghr0vr36zvm7`](https://www.mapillary.com/app/?pKey=1812076225630299) |
| `*.mly_l5ghr0vr_s3_p.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `l5ghr0vr36zvm7`](https://www.mapillary.com/app/?pKey=183143690351334) |
| `*.mly_m4sq4tte98_p.cbin` | adam2 | 11 September 2017 | [Mapillary `M4sQ4tTe98tfcJ5DvSitSQ`](https://www.mapillary.com/app/?pKey=281473807036674) |
| `*.mly_mj83owb4ve_p.cbin` | RyanBush (Mapillary) | 05 April 2026 | [Mapillary `Mj83oWB4VEe9LS`](https://www.mapillary.com/app/?pKey=1630263518027507) |
| `*.mly_mufifihi99_p.cbin` | jris (Mapillary) | 07 September 2019 | [Mapillary `mufifihi99svje`](https://www.mapillary.com/app/?pKey=295606012230132) |
| `*.mly_nmjddq1u_s1_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=299147661808388) |
| `*.mly_nmjddq1u_s4_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=206969060977420) |
| `*.mly_nmjddq1u_s6_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=845349936192943) |
| `*.mly_ortu09wx_s0_p.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `OrtU09WxTtmjbO`](https://www.mapillary.com/app/?pKey=203954777996536) |
| `*.mly_pjfnlt1c_s1_p.cbin` | adam2 (Mapillary) | 15 November 2018 | [Mapillary `pjfnlt1c2plgk0`](https://www.mapillary.com/app/?pKey=318699379687245) |
| `*.mly_qdv4ux4n_s1_p.cbin` | adam2 (Mapillary) | 09 July 2020 | [Mapillary `qdv4ux4nfjs8d1`](https://www.mapillary.com/app/?pKey=461861598222097) |
| `*.mly_r42_p.cbin` | adam2 | 16 June 2017 | [Mapillary sequence `ii7fvkju0hy4s25durag8h`](https://www.mapillary.com/app/?pKey=1805019476326157) |
| `*.mly_rqelsujw_s0_p.cbin` | editid (Mapillary) | 25 April 2025 | [Mapillary `RQElSUJWqBZNFz`](https://www.mapillary.com/app/?pKey=1316705802738685) |
| `*.mly_rqelsujwqb_p.cbin` | editid (Mapillary) | 25 April 2025 | [Mapillary `RQElSUJWqBZNFz`](https://www.mapillary.com/app/?pKey=2373575686354145) |
| `*.mly_rux2354b_s0_p.cbin` | adam2 (Mapillary) | 04 September 2019 | [Mapillary `rux2354blyjz89`](https://www.mapillary.com/app/?pKey=1360727784311322) |
| `*.mly_s76ievzu1z_p.cbin` | erias (Mapillary) | 28 July 2022 | [Mapillary `S76iEVZu1zF5rf`](https://www.mapillary.com/app/?pKey=1280386389209578) |
| `*.mly_slmvcfi1fx_p.cbin` | laye | 17 May 2024 | [Mapillary `SLmVcFI1fX93BweEQzNi8O`](https://www.mapillary.com/app/?pKey=969845447745691) |
| `*.mly_ukmvwllc_s0_p.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `uKmvWllc3m_JUE`](https://www.mapillary.com/app/?pKey=3956690961065192) |
| `*.mly_uszlc7by_s0_p.cbin` | laye (Mapillary) | 17 October 2019 | [Mapillary `USZLC7byiZNVGy`](https://www.mapillary.com/app/?pKey=294344255361065) |
| `*.mly_wgpbvj6od1_p.cbin` | erias (Mapillary) | 28 July 2022 | [Mapillary `wgpBVj6oD1KAm9`](https://www.mapillary.com/app/?pKey=1039493340035745) |
| `*.mly_xb4rjaow_s1_p.cbin` | adam2 (Mapillary) | 04 September 2019 | [Mapillary `xb4rjaow7obsvq`](https://www.mapillary.com/app/?pKey=1373205793052116) |
| `*.mly_xehqo7ak_s0_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `XeHQo7akMGEqAd`](https://www.mapillary.com/app/?pKey=1008805760694070) |
| `*.mly_xul5csythz_p.cbin` | Maganga | 29 March 2024 | [Mapillary `xUl5CSythzcfmYHIMEDB4e`](https://www.mapillary.com/app/?pKey=430287009389137) |
| `*.mly_xupe2znj3i_p.cbin` | swinetown (Mapillary) | 14 August 2026 | [Mapillary `xupe2znJ3iCKN1`](https://www.mapillary.com/app/?pKey=1060198796591719) |
| `*.mly_ycpesboc_s0_p.cbin` | mr1 (Mapillary) | 31 August 2026 | [Mapillary `yCpeSbOcJ5QmTG`](https://www.mapillary.com/app/?pKey=2155784542025871) |
| `*.mly_yms50dup_s0_p.cbin` | 4004 (Mapillary) | 10 June 2026 | [Mapillary `yMS50duP9ctb3C`](https://www.mapillary.com/app/?pKey=2216460052530794) |
| `*.mly_yqtgdzj8t0_p.cbin` | RyanBush (Mapillary) | 03 April 2026 | [Mapillary `YqtGdZJ8T03ShI`](https://www.mapillary.com/app/?pKey=1653665708999502) |
| `*.mly_yvs3t9hy7r_p.cbin` | jris (Mapillary) | 09 September 2019 | [Mapillary `yvs3t9hy7rkxau`](https://www.mapillary.com/app/?pKey=522485688774458) |
| `*.mly_zg9ipio7_s0_p.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `zg9ipIo72wWr64`](https://www.mapillary.com/app/?pKey=985771066625703) |
| `*.mly_zotq2iox_s0_p.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `ZoTQ2IOXemE6Lk`](https://www.mapillary.com/app/?pKey=4083573978639723) |
| `*.mly_zvz_iwdx_s0_p.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `zVz_Iwdx0RpGFp`](https://www.mapillary.com/app/?pKey=1435989880069751) |
| `*.pmx_1da8b52429_p.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `1da8b524-2953-`](https://api.panoramax.xyz/#focus=pic&pic=f9fe5c0d-a2a7-4e11-abe0-3d9e1c56e550) |
| `*.pmx_40108aa21c_p.cbin` | Robot8A (Panoramax) | 16 November 2024 | [Panoramax `40108aa2-1ce5-`](https://api.panoramax.xyz/#focus=pic&pic=7c1be900-2825-4dc1-b243-54d522515517) |
| `*.pmx_553597f524_p.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `553597f5-2458-`](https://api.panoramax.xyz/#focus=pic&pic=85f973f3-97f4-4e92-932b-455c083f5bd3) |
| `*.pmx_9ab51072c0_p.cbin` | Peter Bremer (Panoramax) | 06 July 2024 | [Panoramax `9ab51072-c018-`](https://api.panoramax.xyz/#focus=pic&pic=c988052d-007d-4922-b909-03e35cd117de) |
| `*.pmx_bc07121df1_p.cbin` | Peter Bremer (Panoramax) | 05 July 2024 | [Panoramax `bc07121d-f15c-`](https://api.panoramax.xyz/#focus=pic&pic=b3df91da-5ac5-4728-b856-ffe13c1efcad) |
| `*.mly_y7yrhv-g_g1.cbin` | adam2 (Mapillary) | 20 June 2017 | [Mapillary `Y7yrHV-gvNQFL9`](https://www.mapillary.com/app/?pKey=1057471784780309) |
| `*.mly_pfm9qdbb_g0.cbin` | RyanBush (Mapillary) | 23 October 2025 | [Mapillary `pFM9QdbB4toA5n`](https://www.mapillary.com/app/?pKey=1342839083953944) |
| `*.mly_slmvcfi1_g2.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `SLmVcFI1fX93Bw`](https://www.mapillary.com/app/?pKey=428785903115922) |
| `*.mly_3632or2z_g1.cbin` | adam2 (Mapillary) | 22 March 2018 | [Mapillary `3632or2zc20f6m`](https://www.mapillary.com/app/?pKey=372487637403779) |
| `*.mly_93zk2yqv_g2.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `93zk2yqvf7xv1o`](https://www.mapillary.com/app/?pKey=488954452452796) |
| `*.mly_93zk2yqv_g1.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `93zk2yqvf7xv1o`](https://www.mapillary.com/app/?pKey=511164420058577) |
| `*.mly_3632or2z_g0.cbin` | adam2 (Mapillary) | 22 March 2018 | [Mapillary `3632or2zc20f6m`](https://www.mapillary.com/app/?pKey=2936325906614562) |
| `*.mly_a4rwafph_g1.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `a4RWAFPhfUiEGX`](https://www.mapillary.com/app/?pKey=795940036075906) |
| `*.mly_93zk2yqv_g0.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `93zk2yqvf7xv1o`](https://www.mapillary.com/app/?pKey=1133477350505690) |
| `*.mly_a4rwafph_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `a4RWAFPhfUiEGX`](https://www.mapillary.com/app/?pKey=1033502135157759) |
| `*.mly_pdk5sjn2_g1.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `Pdk5sjN2E6nt9G`](https://www.mapillary.com/app/?pKey=881488190533915) |
| `*.mly_w1gawc0f_g1.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `w1gAWC0FEkI9xb`](https://www.mapillary.com/app/?pKey=397671459996819) |
| `*.mly_l6zytkvs_g1.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `L6ZYTkvs5ld41P`](https://www.mapillary.com/app/?pKey=1017747829724846) |
| `*.mly_gvocsrqa_g1.cbin` | adam2 (Mapillary) | 31 May 2018 | [Mapillary `gvocsrqacklgy5`](https://www.mapillary.com/app/?pKey=893381954559217) |
| `*.mly_w1gawc0f_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `w1gAWC0FEkI9xb`](https://www.mapillary.com/app/?pKey=8010010432460177) |
| `*.mly_pdk5sjn2_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `Pdk5sjN2E6nt9G`](https://www.mapillary.com/app/?pKey=506010931896759) |
| `*.mly_l6zytkvs_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `L6ZYTkvs5ld41P`](https://www.mapillary.com/app/?pKey=991435479372419) |
| `*.mly_ccsi2jgd_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `CcSI2JGdNjY0ib`](https://www.mapillary.com/app/?pKey=877428054233175) |
| `*.mly_fsag3pos_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `FsaG3POSrj0dIm`](https://www.mapillary.com/app/?pKey=1221268962378605) |
| `*.mly_ccsi2jgd_g1.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `CcSI2JGdNjY0ib`](https://www.mapillary.com/app/?pKey=288680967652547) |
| `*.mly_3632or2z_g3.cbin` | adam2 (Mapillary) | 22 March 2018 | [Mapillary `3632or2zc20f6m`](https://www.mapillary.com/app/?pKey=2825001351084774) |
| `*.mly_phdsmvf6_g0.cbin` | edloach (Mapillary) | 01 June 2024 | [Mapillary `phdSMvf6bTe5IG`](https://www.mapillary.com/app/?pKey=1379317326090247) |
| `*.mly_phdsmvf6_g1.cbin` | edloach (Mapillary) | 01 June 2024 | [Mapillary `phdSMvf6bTe5IG`](https://www.mapillary.com/app/?pKey=487405186954232) |
| `*.mly_lljmejc3_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `LlJMejC32AYUGZ`](https://www.mapillary.com/app/?pKey=7814756785310943) |
| `*.mly_bxlv3ude_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `bxlv3UDejoAuIZ`](https://www.mapillary.com/app/?pKey=467424632854802) |
| `*.mly_sdoyh15m_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `SdOYH15Me7uVsR`](https://www.mapillary.com/app/?pKey=502237352389690) |
| `*.mly_ftenucnw_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `fTENuCnWoX2USb`](https://www.mapillary.com/app/?pKey=2258945087785685) |
| `*.mly_f8fo6jlr_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `f8Fo6JLRTdHACK`](https://www.mapillary.com/app/?pKey=1143376676742619) |
| `*.mly_jwprfuzv_g2.cbin` | adam2 (Mapillary) | 02 March 2017 | [Mapillary `jwprfuzvylf9hj`](https://www.mapillary.com/app/?pKey=928300608003984) |
| `*.mly_l5ghr0vr_g0.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `l5ghr0vr36zvm7`](https://www.mapillary.com/app/?pKey=879670049427922) |
| `*.mly_m_p5kvrp_g0.cbin` | adam2 (Mapillary) | 02 March 2017 | [Mapillary `M_P5KvRpRDZ-hm`](https://www.mapillary.com/app/?pKey=194461772517990) |
| `*.kv_1336213_g26.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g22.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g23.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.mly_rfc4g8ux_g2.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `rfc4g8uxityjms`](https://www.mapillary.com/app/?pKey=825603801398018) |
| `*.mly_1y7nhcfe_g2.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `1Y7nHcFEqkaqon`](https://www.mapillary.com/app/?pKey=1788423021359892) |
| `*.mly_zvz_iwdx_g2.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `zVz_Iwdx0RpGFp`](https://www.mapillary.com/app/?pKey=1603340470055544) |
| `*.mly_6zlw3bwi_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `6zLw3bWImGtaXE`](https://www.mapillary.com/app/?pKey=1659146854840582) |
| `*.mly_1y7nhcfe_g1.cbin` | laye (Mapillary) | 14 March 2019 | [Mapillary `1Y7nHcFEqkaqon`](https://www.mapillary.com/app/?pKey=517347349396846) |
| `*.kv_1336213_g21.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g37.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.mly_7pwt23mk_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `7pWT23MkFczD1S`](https://www.mapillary.com/app/?pKey=673884358289516) |
| `*.mly_vfx91nmq_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `vfx91NMq7bZDrO`](https://www.mapillary.com/app/?pKey=1074225787436864) |
| `*.mly_rgr4fwio_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `Rgr4fWIou30Etq`](https://www.mapillary.com/app/?pKey=1053647066770168) |
| `*.mly_cjynurdb_g0.cbin` | southglos (Mapillary) | 27 July 2024 | [Mapillary `cjYnURDBHLiCw0`](https://www.mapillary.com/app/?pKey=472596582190707) |
| `*.mly_rfc4g8ux_g0.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `rfc4g8uxityjms`](https://www.mapillary.com/app/?pKey=1098244670650112) |
| `*.mly_mwgtc2pj_g0.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `MwgTc2PjHEVtvu`](https://www.mapillary.com/app/?pKey=2093322828099187) |
| `*.mly_rv1x4z6w_g0.cbin` | adam2 (Mapillary) | 24 January 2018 | [Mapillary `rv1x4z6wz00b54`](https://www.mapillary.com/app/?pKey=768002730572578) |
| `*.mly_rqelsujw_g1.cbin` | editid (Mapillary) | 25 April 2025 | [Mapillary `RQElSUJWqBZNFz`](https://www.mapillary.com/app/?pKey=3849530998629959) |
| `*.mly_ad95rsmz_g0.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `Ad95rsMZaj1LhH`](https://www.mapillary.com/app/?pKey=769405459549703) |
| `*.mly_r7vhm0jo_g0.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `R7VhM0jovPlA53`](https://www.mapillary.com/app/?pKey=1143728913442331) |
| `*.mly_rqelsujw_g3.cbin` | editid (Mapillary) | 25 April 2025 | [Mapillary `RQElSUJWqBZNFz`](https://www.mapillary.com/app/?pKey=651231911090390) |
| `*.mly_hfsawpij_g0.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `hfSaWPIjszKrB0`](https://www.mapillary.com/app/?pKey=482232064235642) |
| `*.mly_qgdxvh72_g0.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `qGdXVH72z8P94A`](https://www.mapillary.com/app/?pKey=1535601237516429) |
| `*.mly_hfsawpij_g1.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `hfSaWPIjszKrB0`](https://www.mapillary.com/app/?pKey=322640434043574) |
| `*.mly_qgdxvh72_g2.cbin` | southglos (Mapillary) | 09 February 2026 | [Mapillary `qGdXVH72z8P94A`](https://www.mapillary.com/app/?pKey=2076666823180443) |
| `*.mly_p9dywjw8_g1.cbin` | adam2 (Mapillary) | 24 January 2018 | [Mapillary `p9dywjw8e8ppcw`](https://www.mapillary.com/app/?pKey=488838192166460) |
| `*.mly_rv1x4z6w_g1.cbin` | adam2 (Mapillary) | 24 January 2018 | [Mapillary `rv1x4z6wz00b54`](https://www.mapillary.com/app/?pKey=2041506455991912) |
| `*.mly_7gjv32cs_g0.cbin` | adam2 (Mapillary) | 05 September 2019 | [Mapillary `7gjv32cs3tv9pn`](https://www.mapillary.com/app/?pKey=763339397712230) |
| `*.mly_9wktsaqq_g1.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `9wktSAqq0m7hGo`](https://www.mapillary.com/app/?pKey=3978751265549844) |
| `*.mly_ntkp2-2a_g0.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `nTKp2-2aac-GMl`](https://www.mapillary.com/app/?pKey=183281653659175) |
| `*.mly_9wktsaqq_g0.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `9wktSAqq0m7hGo`](https://www.mapillary.com/app/?pKey=195076725778348) |
| `*.mly_9wktsaqq_g2.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `9wktSAqq0m7hGo`](https://www.mapillary.com/app/?pKey=530378348330663) |
| `*.mly_zan6hqjz_g1.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `zan6hqjzb9zyy7`](https://www.mapillary.com/app/?pKey=4212394978811008) |
| `*.mly_ksqipeu9_g0.cbin` | edloach (Mapillary) | 03 January 2022 | [Mapillary `KSQIpeu9PXsl4G`](https://www.mapillary.com/app/?pKey=608446843753243) |
| `*.mly_ntkp2-2a_g1.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `nTKp2-2aac-GMl`](https://www.mapillary.com/app/?pKey=2323474661120109) |
| `*.mly_1hrtmpds_g1.cbin` | adam2 (Mapillary) | 13 July 2017 | [Mapillary `1hrtmpdsjer7op`](https://www.mapillary.com/app/?pKey=682020245877524) |
| `*.mly_fwlc6hvg_g0.cbin` | adam2 (Mapillary) | 20 June 2017 | [Mapillary `fwlc6hvgot1do5`](https://www.mapillary.com/app/?pKey=1099112997275100) |
| `*.mly_u7keamyv_g3.cbin` | laye (Mapillary) | 07 August 2018 | [Mapillary `U7keAmYvRnGPKR`](https://www.mapillary.com/app/?pKey=249388526935554) |
| `*.mly_wpaftbje_g1.cbin` | laye (Mapillary) | 17 May 2024 | [Mapillary `wpAftBje827z9n`](https://www.mapillary.com/app/?pKey=983279203433105) |
| `*.mly_y7yrhv-g_g0.cbin` | adam2 (Mapillary) | 20 June 2017 | [Mapillary `Y7yrHV-gvNQFL9`](https://www.mapillary.com/app/?pKey=551617702485530) |
| `*.mly_lpetzwrh_g0.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `LpeTZWRHN8jpbu`](https://www.mapillary.com/app/?pKey=925127211645379) |
| `*.mly_ia4yidh9_g0.cbin` | adam2 (Mapillary) | 11 September 2017 | [Mapillary `ia4yidh9k6c46j`](https://www.mapillary.com/app/?pKey=261200798674956) |
| `*.mly_ytrm28hs_g0.cbin` | OrangeHurst97 (Mapillary) | 26 July 2024 | [Mapillary `YTrM28HSnQ9lcG`](https://www.mapillary.com/app/?pKey=464442759816002) |
| `*.kv_1338255_g8.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g10.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1330533_g2.cbin` | osmuk-waylens (Kartaview) | 27 January 2019 | [Kartaview `1330533`](https://kartaview.org/details/1330533/0) |
| `*.kv_1330533_g14.cbin` | osmuk-waylens (Kartaview) | 27 January 2019 | [Kartaview `1330533`](https://kartaview.org/details/1330533/0) |
| `*.kv_1338255_g2.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g20.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g24.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g1.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g15.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g9.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g16.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g17.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g11.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1330533_g13.cbin` | osmuk-waylens (Kartaview) | 27 January 2019 | [Kartaview `1330533`](https://kartaview.org/details/1330533/0) |
| `*.kv_1338255_g18.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1330533_g7.cbin` | osmuk-waylens (Kartaview) | 27 January 2019 | [Kartaview `1330533`](https://kartaview.org/details/1330533/0) |
| `*.kv_1330533_g18.cbin` | osmuk-waylens (Kartaview) | 27 January 2019 | [Kartaview `1330533`](https://kartaview.org/details/1330533/0) |
| `*.kv_1338255_g25.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g26.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.kv_1338255_g12.cbin` | osmuk-waylens (Kartaview) | 07 February 2019 | [Kartaview `1338255`](https://kartaview.org/details/1338255/0) |
| `*.mly_ho8odlv7_g0.cbin` | laye (Mapillary) | 17 August 2018 | [Mapillary `HO8oDLv78tHl-o`](https://www.mapillary.com/app/?pKey=1654787644909889) |
| `*.mly_nmjddq1u_g2.cbin` | edloach (Mapillary) | 07 March 2015 | [Mapillary `NMJDDQ1uF62gyy`](https://www.mapillary.com/app/?pKey=463681521359931) |
| `*.kv_1336213_g35.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g4.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g31.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g34.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.mly_ewqaq4sn_g0.cbin` | laye (Mapillary) | 27 January 2019 | [Mapillary `ewqaQ4snHAsHl4`](https://www.mapillary.com/app/?pKey=484537622748940) |
| `*.kv_1336213_g18.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g29.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.kv_1336213_g17.cbin` | osmuk-waylens (Kartaview) | 02 February 2019 | [Kartaview `1336213`](https://kartaview.org/details/1336213/0) |
| `*.mly_cegra85a_g1.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `cegra85ado24yr`](https://www.mapillary.com/app/?pKey=1057314281464760) |
| `*.mly_skdcr21i_g1.cbin` | adam2 (Mapillary) | 07 February 2018 | [Mapillary `sKDcr21iq0nG5E`](https://www.mapillary.com/app/?pKey=2094899270688106) |
| `*.mly_cegra85a_g2.cbin` | adam2 (Mapillary) | 24 July 2018 | [Mapillary `cegra85ado24yr`](https://www.mapillary.com/app/?pKey=954599821980237) |
| `*.mly_mopcu21w_g0.cbin` | adam2 (Mapillary) | 31 May 2018 | [Mapillary `mopcu21w33wsxp`](https://www.mapillary.com/app/?pKey=1411132252601444) |
