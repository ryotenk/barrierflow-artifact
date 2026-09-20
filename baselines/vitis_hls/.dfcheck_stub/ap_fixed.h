#ifndef AP_FIXED_STUB
#define AP_FIXED_STUB
template<int W,int I> struct ap_fixed { double v;
  ap_fixed():v(0){} ap_fixed(double x):v(x){} ap_fixed(int x):v(x){}
  template<int A,int B> ap_fixed(const ap_fixed<A,B>&o):v(o.v){}
  operator double() const {return v;}
  ap_fixed& operator+=(const ap_fixed&o){v+=o.v;return *this;}
  ap_fixed operator*(const ap_fixed&o) const {return ap_fixed(v*o.v);}
  ap_fixed operator+(const ap_fixed&o) const {return ap_fixed(v+o.v);}
  ap_fixed operator/(const ap_fixed&o) const {return ap_fixed(v/o.v);}
  bool operator==(const ap_fixed&o) const {return v==o.v;} };
#endif
