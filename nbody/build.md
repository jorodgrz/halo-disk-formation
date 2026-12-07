# Building SWIFT and getting the EAGLE tables

All runs used SWIFT (Schaller et al. 2024, arXiv:2305.13380) at commit `7e845f3` (2026-12-02), built on macOS with
Apple silicon and Homebrew. Run these from the project root.

## SWIFT

```
brew install autoconf automake libtool hdf5 gsl
git clone https://github.com/SWIFTSIM/SWIFT.git nbody/codes/swiftsim
cd nbody/codes/swiftsim
git checkout 7e845f34bc536d57c9f47b761fe76de84050a203
./autogen.sh
CPPFLAGS="-I/opt/homebrew/include" LDFLAGS="-L/opt/homebrew/lib" ./configure \
    --with-subgrid=EAGLE --with-hydro=sphenix --with-kernel=wendland-C2 --disable-mpi \
    --with-hdf5=$(brew --prefix hdf5)/bin/h5cc --with-gsl
make -j8
cd ../../..
```

The configure summary should list hydro `sphenix`, kernel `wendland-C2`, cooling `EAGLE (Wiersma+09 tables)`,
EAGLE star formation, feedback and entropy floor, and gravity multipole order 4.

## EAGLE tables

The tables come from the SWIFT web storage. Download them, check them, and unpack them into `nbody/tables/`:

```
mkdir -p nbody/tables && cd nbody/tables
B=http://virgodb.cosma.dur.ac.uk/swift-webstorage
curl -fLO $B/CoolingTables/EAGLE/coolingtables.tar.gz    # Wiersma, Schaye & Smith 2009 cooling rates, HM01 UV background
curl -fLO $B/YieldTables/EAGLE/yieldtables.tar.gz        # Wiersma et al. 2009b yields and lifetimes
curl -fLO $B/YieldTables/EAGLE/photometry.tar.gz         # needed by the EAGLE stars module, not used in the analysis
shasum -a 256 -c <<EOF
228ec92871e8170a181ca5fb80a591b33daec4475a30b9482419f127670a1543  coolingtables.tar.gz
c15d887adcd26d0998a0e8b5ad2f72a7a60d3e59df73ef53969891ab1f511bd1  yieldtables.tar.gz
af81132745bb152ef6908a46d25826cdc4efdb939ca0a053c2039ad710c2a45f  photometry.tar.gz
EOF
for f in *.tar.gz; do tar -xzf $f; done && rm *.tar.gz
cd ../..
```

All three checks must print `OK`. These checksums were taken on 2026-12-06 from archives that unpack to exactly
the tables used for the runs (55 cooling, 6 yield and 10 photometry files).
