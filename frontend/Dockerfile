FROM node:22-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci
COPY . .
ARG NEXT_PUBLIC_RETINA_API=http://127.0.0.1:8000
ENV NEXT_PUBLIC_RETINA_API=$NEXT_PUBLIC_RETINA_API
RUN npm run build
CMD ["npm", "run", "start"]
