#include <math.h>
void node_MatMul(const float A[3][7], const float B[7][19], float Y[3][19]) {
 for (int i=0; i<3; ++i) {
  for (int j=0; j<19; ++j) {
   Y[i][j]=0;
   for (int k=0; k<7; ++k) Y[i][j] += A[i][k]*B[k][j];
  }
 }
}
void node_Add(const float A[19], const float B[19], float Y[19]) {
 for(int i=0;i<19;i++) Y[i]=A[i]+B[i];
}
void node_Relu(const float A[19], float Y[19]) {
 for(int i=0;i<19;i++) Y[i]=A[i]>0 ? A[i] : 0;
}
void node_Transpose(const float A[3][19], float Y[19][3]) {
 for(int i=0;i<3;i++) for(int j=0;j<19;j++) Y[j][i]=A[i][j];
}
void node_Softmax(const float A[2][19], float Y[2][19]) {
 for(int r=0;r<2;r++) {
  float maximum=-1e30f;
  for(int i=0;i<19;i++) if(A[r][i]>maximum) maximum=A[r][i];
  float sum=0;
  for(int i=0;i<19;i++) { Y[r][i]=expf(A[r][i]-maximum); sum+=Y[r][i]; }
  for(int i=0;i<19;i++) Y[r][i]/=sum;
 }
}
void node_Conv(const float input[1][2][5][23], const float weight[3][2][3][3], float Y[1][3][3][21]) {
 for(int b=0;b<1;b++) for(int m=0;m<3;m++) for(int o0=0;o0<3;o0++) for(int o1=0;o1<21;o1++) {
  Y[b][m][o0][o1]=0;
  for(int c=0;c<2;c++) for(int k0=0;k0<3;k0++) for(int k1=0;k1<3;k1++)
   Y[b][m][o0][o1]+=input[b][c][o0+k0][o1+k1]*weight[m][c][k0][k1];
 }
}
void node_Sigmoid(const float X[19], float Y[19]) {
 for(int i=0;i<19;i++) Y[i]=1.0f/(1.0f+expf(-X[i]));
}
void node_Silu(const float X[19], float Y[19]) {
 for(int i=0;i<19;i++) Y[i]=X[i]/(1.0f+expf(-X[i]));
}
void node_Sin(const float X[19], float Y[19]) {
 for(int i=0;i<19;i++) Y[i]=sinf(X[i]);
}
void node_Slice(const float X[38], float Y[19]) {
 for(int i=0;i<19;i++) Y[i]=X[i*2];
}
